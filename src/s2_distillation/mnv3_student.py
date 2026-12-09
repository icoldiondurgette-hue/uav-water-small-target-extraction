#!/usr/bin/env python3
"""
Stage 2 Student Architecture:
  ImageNet-pretrained MobileNetV3-Small encoder + 1/4-resolution FG/BG dual-branch separation
  (UNet-style skip + low-res BG fusion + FarSegSoftModulation) + Teacher-initialized P2DecoupledHead.

Maintains the EXACT input/output contract as V0BaseClosedLoopDetector & LightS2StudentDetector:
  forward_s2(image, radar5=None) -> (F_fg [B,64,H/4,W/4], F_bg [B,64,H/4,W/4], act_logits [B,1,H/4,W/4])
  forward(image, radar5=None)    -> dict(act_logits, obj_logits, reg_pred, cls_logits, F_fg, F_bg)
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from p2_block_detector import ConvBNReLU, FarSegSoftModulation, P2DecoupledHead
from student_model import DSConvBlock


class MobileNetV3SmallStudentDetector(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        mid_dim: int = 64,
        out_dim: int = 64,
        head_dim: int = 128,
        head_convs: int = 4,
        pretrained: bool = True,
        encoder_name: str = "mobilenetv3_small_100",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.stride = 4
        self.dim = out_dim
        self.mid_dim = mid_dim
        self.head_dim = head_dim
        self.head_convs = head_convs
        self.use_radar_gate = False
        self.encoder_name = encoder_name

        # Extract 4 hierarchical stages at strides 4, 8, 16, 32
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        reductions = list(self.encoder.feature_info.reduction())
        assert reductions == [4, 8, 16, 32], f"Expected strides [4,8,16,32], got {reductions}"
        c1, c2, c3, c4 = self.encoder.feature_info.channels()
        self.enc_channels = (c1, c2, c3, c4)

        # Lateral 1x1 projections
        self.lat1 = ConvBNReLU(c1, mid_dim, k=1, p=0)
        self.lat2 = ConvBNReLU(c2, mid_dim, k=1, p=0)
        self.lat3 = ConvBNReLU(c3, mid_dim, k=1, p=0)
        self.lat4 = ConvBNReLU(c4, mid_dim, k=1, p=0)

        # Low-resolution background context fusion at 1/8
        self.bg_fuse = nn.Sequential(
            ConvBNReLU(mid_dim * 3, mid_dim, k=1, p=0),
            DSConvBlock(mid_dim, mid_dim, stride=1, use_residual=True),
        )

        # Top-down foreground high-res skip fusion up to 1/4
        self.fg_up3 = nn.Sequential(
            ConvBNReLU(mid_dim * 2, mid_dim, k=1, p=0),
            DSConvBlock(mid_dim, mid_dim, stride=1, use_residual=True),
        )
        self.fg_up2 = nn.Sequential(
            ConvBNReLU(mid_dim * 2, mid_dim, k=1, p=0),
            DSConvBlock(mid_dim, mid_dim, stride=1, use_residual=True),
        )
        self.fg_up1 = nn.Sequential(
            ConvBNReLU(mid_dim * 2, mid_dim, k=1, p=0),
            DSConvBlock(mid_dim, mid_dim, stride=1, use_residual=True),
        )

        # Soft foreground-background modulation (FarSeg++)
        self.farseg_mod = FarSegSoftModulation(dim=mid_dim)

        # Output projections to 64 channels matching P2DecoupledHead
        self.fg_proj = ConvBNReLU(mid_dim, out_dim, k=1, p=0)
        self.bg_proj = ConvBNReLU(mid_dim, out_dim, k=1, p=0)

        # Active mask head at 1/4 resolution
        self.act_head = nn.Sequential(
            ConvBNReLU(out_dim, out_dim // 2, k=3, p=1),
            nn.Conv2d(out_dim // 2, 1, kernel_size=1),
        )
        nn.init.constant_(self.act_head[-1].bias, -2.5)

        # Exact P2 decoupled detection head (initialized from teacher weights before training)
        self.p2_head = P2DecoupledHead(
            in_dim=out_dim, head_dim=head_dim, num_classes=num_classes, num_convs=head_convs
        )

    def get_param_groups(self, enc_lr: float = 5e-5, other_lr: float = 2e-4, weight_decay: float = 1e-2):
        enc_params = list(self.encoder.parameters())
        enc_ids = {id(p) for p in enc_params}
        other_params = [p for p in self.parameters() if id(p) not in enc_ids]
        return [
            {"params": enc_params, "lr": enc_lr, "weight_decay": weight_decay, "name": "encoder"},
            {"params": other_params, "lr": other_lr, "weight_decay": weight_decay, "name": "student_other_and_p2"},
        ]

    def estimate_p2_gflops(self, h4: int, w4: int, n_active_tiles: int = None, tile_size: int = 32, halo: int = 4) -> float:
        c, hd, k, nc = self.dim, self.head_dim, self.num_classes, self.head_convs
        macs_per_px = (
            9 * (c * hd + (nc - 1) * hd * hd) + hd * 5
            + 9 * (2 * c * hd + (nc - 1) * hd * hd) + hd * k
        )
        px = (h4 * w4) if n_active_tiles is None else (n_active_tiles * (tile_size + 2 * halo) ** 2)
        return float(2.0 * macs_per_px * px / 1e9)

    def forward_s2(self, image: torch.Tensor, radar5: torch.Tensor = None):
        s1, s2, s3, s4 = self.encoder(image)  # 1/4, 1/8, 1/16, 1/32

        p1 = self.lat1(s1)
        p2 = self.lat2(s2)
        p3 = self.lat3(s3)
        p4 = self.lat4(s4)

        b3 = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        b4 = F.interpolate(p4, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        bg_18 = self.bg_fuse(torch.cat([p2, b3, b4], dim=1))
        bg_m = F.interpolate(bg_18, size=p1.shape[-2:], mode="bilinear", align_corners=False)

        u3 = self.fg_up3(torch.cat([p3, F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        u2 = self.fg_up2(torch.cat([p2, F.interpolate(u3, size=p2.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        fg_m = self.fg_up1(torch.cat([p1, F.interpolate(u2, size=p1.shape[-2:], mode="bilinear", align_corners=False)], dim=1))

        fg_m = self.farseg_mod(fg_m, bg_m)

        f_fg = self.fg_proj(fg_m)
        f_bg = self.bg_proj(bg_m)
        act_logits = self.act_head(f_fg)
        return f_fg, f_bg, act_logits

    def forward(self, image: torch.Tensor, radar5: torch.Tensor = None):
        f_fg, f_bg, act_logits = self.forward_s2(image, radar5)
        obj, reg, cls = self.p2_head(f_fg, f_bg)
        return {
            "act_logits": act_logits,
            "obj_logits": obj,
            "reg_pred": reg,
            "cls_logits": cls,
            "F_fg": f_fg,
            "F_bg": f_bg,
        }
