#!/usr/bin/env python3
"""
Exp2 Lightweight S2 Student Detector + Shared Block-Sparse / Top-K Inference Utilities.
- Single unified lightweight student architecture shared by S1, S2, S3:
  * 4-stage Depthwise-Separable Conv encoder: strides 4/8/16/32, channels 24/48/96/160
  * Internal FG skip + BG context fusion unified at 32 channels + FarSegSoftModulation(32)
  * 1x1 projection to 64 channels (F_fg, F_bg) matching existing P2DecoupledHead interface
  * Exact P2DecoupledHead (4-conv decoupled loc/cls, Softplus+0.5 box reg)
- Shared block-sparse / Top-K runner for identical evaluation across T, S1, S2, S3.
"""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms

from p2_block_detector import (
    ConvBNReLU,
    FarSegSoftModulation,
    P2DecoupledHead,
    decode_dense_predictions,
)


class DSConvBlock(nn.Module):
    """Depthwise-Separable Conv block (DW 3x3 + BN + ReLU + PW 1x1 + BN + ReLU) with optional residual."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_residual: bool = True):
        super().__init__()
        self.use_res = use_residual and (stride == 1) and (in_ch == out_ch)
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(self.dw(x))
        if self.use_res:
            y = y + x
        return self.act(y)


class LightS2StudentDetector(nn.Module):
    """
    Lightweight S2 Student + existing P2DecoupledHead.
    Exact same input/output contract as V0BaseClosedLoopDetector:
      forward_s2(image, radar5=None) -> (F_fg [B,64,H/4,W/4], F_bg [B,64,H/4,W/4], act_logits [B,1,H/4,W/4])
      forward(image, radar5=None)    -> dict(act_logits, obj_logits, reg_pred, cls_logits, F_fg, F_bg)
    """
    def __init__(
        self,
        num_classes: int = 5,
        enc_channels=(24, 48, 96, 160),
        mid_dim: int = 32,
        out_dim: int = 64,
        head_dim: int = 128,
        head_convs: int = 4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.stride = 4
        self.dim = out_dim
        self.mid_dim = mid_dim
        self.head_dim = head_dim
        self.head_convs = head_convs
        self.use_radar_gate = False

        c1, c2, c3, c4 = enc_channels

        # Stage 1 (stride 4): Conv3x3 s=2 -> DSConv s=2 -> 2x DSConv s=1
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            DSConvBlock(16, c1, stride=2, use_residual=False),
            DSConvBlock(c1, c1, stride=1, use_residual=True),
            DSConvBlock(c1, c1, stride=1, use_residual=True),
        )
        # Stage 2 (stride 8)
        self.stage2 = nn.Sequential(
            DSConvBlock(c1, c2, stride=2, use_residual=False),
            DSConvBlock(c2, c2, stride=1, use_residual=True),
            DSConvBlock(c2, c2, stride=1, use_residual=True),
        )
        # Stage 3 (stride 16)
        self.stage3 = nn.Sequential(
            DSConvBlock(c2, c3, stride=2, use_residual=False),
            DSConvBlock(c3, c3, stride=1, use_residual=True),
            DSConvBlock(c3, c3, stride=1, use_residual=True),
            DSConvBlock(c3, c3, stride=1, use_residual=True),
        )
        # Stage 4 (stride 32)
        self.stage4 = nn.Sequential(
            DSConvBlock(c3, c4, stride=2, use_residual=False),
            DSConvBlock(c4, c4, stride=1, use_residual=True),
            DSConvBlock(c4, c4, stride=1, use_residual=True),
        )

        # Unify lateral projections at mid_dim = 32
        self.lat1 = ConvBNReLU(c1, mid_dim, k=1, p=0)
        self.lat2 = ConvBNReLU(c2, mid_dim, k=1, p=0)
        self.lat3 = ConvBNReLU(c3, mid_dim, k=1, p=0)
        self.lat4 = ConvBNReLU(c4, mid_dim, k=1, p=0)

        # Low-resolution background context fusion at 1/8 (mid_dim = 32)
        self.bg_fuse = nn.Sequential(
            ConvBNReLU(mid_dim * 3, mid_dim, k=1, p=0),
            DSConvBlock(mid_dim, mid_dim, stride=1, use_residual=True),
        )

        # Top-down foreground high-res skip fusion at mid_dim = 32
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

        # Soft foreground-background modulation at mid_dim = 32
        self.farseg_mod = FarSegSoftModulation(dim=mid_dim)

        # Project F_fg and F_bg from 32 -> 64 channels for P2 compatibility
        self.fg_proj = ConvBNReLU(mid_dim, out_dim, k=1, p=0)
        self.bg_proj = ConvBNReLU(mid_dim, out_dim, k=1, p=0)

        # Lightweight active mask head at 1/4 scale
        self.act_head = nn.Sequential(
            ConvBNReLU(out_dim, mid_dim, k=3, p=1),
            nn.Conv2d(mid_dim, 1, kernel_size=1),
        )
        nn.init.constant_(self.act_head[-1].bias, -2.5)

        # Exact P2 decoupled detection head
        self.p2_head = P2DecoupledHead(
            in_dim=out_dim, head_dim=head_dim, num_classes=num_classes, num_convs=head_convs
        )

    def estimate_p2_gflops(self, h4: int, w4: int, n_active_tiles: int = None, tile_size: int = 32, halo: int = 4) -> float:
        c, hd, k, nc = self.dim, self.head_dim, self.num_classes, self.head_convs
        macs_per_px = (
            9 * (c * hd + (nc - 1) * hd * hd) + hd * 5
            + 9 * (2 * c * hd + (nc - 1) * hd * hd) + hd * k
        )
        px = (h4 * w4) if n_active_tiles is None else (n_active_tiles * (tile_size + 2 * halo) ** 2)
        return float(2.0 * macs_per_px * px / 1e9)

    def forward_s2(self, image: torch.Tensor, radar5: torch.Tensor = None):
        s1 = self.stage1(image)  # 1/4
        s2 = self.stage2(s1)     # 1/8
        s3 = self.stage3(s2)     # 1/16
        s4 = self.stage4(s3)     # 1/32

        p1 = self.lat1(s1)
        p2 = self.lat2(s2)
        p3 = self.lat3(s3)
        p4 = self.lat4(s4)

        b3 = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        b4 = F.interpolate(p4, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        bg_18 = self.bg_fuse(torch.cat([p2, b3, b4], dim=1))
        bg_32 = F.interpolate(bg_18, size=p1.shape[-2:], mode="bilinear", align_corners=False)

        u3 = self.fg_up3(torch.cat([p3, F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        u2 = self.fg_up2(torch.cat([p2, F.interpolate(u3, size=p2.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        fg_32 = self.fg_up1(torch.cat([p1, F.interpolate(u2, size=p1.shape[-2:], mode="bilinear", align_corners=False)], dim=1))

        fg_32 = self.farseg_mod(fg_32, bg_32)

        f_fg = self.fg_proj(fg_32)
        f_bg = self.bg_proj(bg_32)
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


@torch.no_grad()
def run_model_block_sparse(
    model: nn.Module,
    image: torch.Tensor,
    act_thresh: float = 0.60,
    top_k_tiles: int = None,
    tile_size: int = 32,
    halo: int = 4,
    force_full: bool = False,
    score_thresh: float = 0.30,
    nms_iou: float = 0.50,
    max_dets: int = 100,
):
    """
    Unified, strictly identical block-sparse / Top-K / Dense execution for BOTH Teacher and Student models.
    Handles K=0 cleanly without errors.
    Returns timing breakdown (s2_ms, gather_ms, p2_ms, decode_ms) + active_tiles + boxes/scores/labels.
    """
    assert image.shape[0] == 1, "Expected batch size 1"
    is_cuda = image.is_cuda

    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    f_fg, f_bg, act_logits = model.forward_s2(image, None)
    if is_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    _, C, H4, W4 = f_fg.shape
    stride = getattr(model, "stride", 4)
    act_prob = torch.sigmoid(act_logits)  # [1, 1, H4, W4]
    Gh = math.ceil(H4 / tile_size)
    Gw = math.ceil(W4 / tile_size)
    pad_b = Gh * tile_size - H4
    pad_r = Gw * tile_size - W4
    n_total = Gh * Gw

    ap_pad = F.pad(act_prob, (0, pad_r, 0, pad_b), mode="constant", value=0.0) if (pad_r > 0 or pad_b > 0) else act_prob
    tile_max = F.max_pool2d(ap_pad, kernel_size=tile_size, stride=tile_size)[0, 0]  # [Gh, Gw]

    if force_full:
        active_tiles = torch.ones((Gh, Gw), dtype=torch.bool, device=image.device)
    elif top_k_tiles is not None:
        k_sel = max(0, min(int(top_k_tiles), n_total))
        active_tiles = torch.zeros((Gh, Gw), dtype=torch.bool, device=image.device)
        if k_sel > 0:
            flat = tile_max.reshape(-1)
            # Deterministic tie-breaking by small index epsilon
            eps = torch.arange(n_total, device=image.device, dtype=flat.dtype) * (-1e-7)
            topk_idx = torch.topk(flat + eps, k=k_sel, largest=True, sorted=True).indices
            active_tiles.reshape(-1)[topk_idx] = True
    else:
        active_tiles = tile_max >= act_thresh

    active_coords = torch.nonzero(active_tiles, as_tuple=False)  # [K, 2]
    n_active = int(active_coords.shape[0])

    if n_active == 0:
        if is_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        return {
            "boxes": torch.zeros((0, 4), device=image.device),
            "scores": torch.zeros((0,), device=image.device),
            "labels": torch.zeros((0,), dtype=torch.long, device=image.device),
            "active_tiles": active_tiles,
            "tile_max": tile_max,
            "n_active_tiles": 0,
            "n_total_tiles": n_total,
            "active_tile_ratio": 0.0,
            "s2_ms": (t1 - t0) * 1000.0,
            "gather_ms": (t2 - t1) * 1000.0,
            "p2_ms": 0.0,
            "decode_ms": 0.0,
            "p2_gflops": 0.0,
        }

    # GPU vectorized pad + unfold gather
    fg_p = F.pad(f_fg, (halo, pad_r + halo, halo, pad_b + halo), mode="replicate")
    bg_p = F.pad(f_bg, (halo, pad_r + halo, halo, pad_b + halo), mode="replicate")
    blk = tile_size + 2 * halo
    fg_tiles = fg_p[0].unfold(1, blk, tile_size).unfold(2, blk, tile_size).permute(1, 2, 0, 3, 4)
    bg_tiles = bg_p[0].unfold(1, blk, tile_size).unfold(2, blk, tile_size).permute(1, 2, 0, 3, 4)
    ty, tx = active_coords[:, 0], active_coords[:, 1]
    fg_batch = fg_tiles[ty, tx].contiguous()
    bg_batch = bg_tiles[ty, tx].contiguous()
    if is_cuda:
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    obj_b, reg_b, cls_b = model.p2_head(fg_batch, bg_batch)
    if is_cuda:
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    if halo > 0:
        obj_b = obj_b[:, :, halo:-halo, halo:-halo]
        reg_b = reg_b[:, :, halo:-halo, halo:-halo]
        cls_b = cls_b[:, :, halo:-halo, halo:-halo]

    obj_p = torch.sigmoid(obj_b[:, 0])
    cls_p = torch.sigmoid(cls_b)
    cls_max, cls_idx = cls_p.max(dim=1)
    comb_score = torch.sqrt((obj_p * cls_max).clamp_min(1e-8))

    idx = torch.nonzero(comb_score >= score_thresh, as_tuple=False)
    if idx.shape[0] == 0:
        boxes = torch.zeros((0, 4), device=image.device)
        scores = torch.zeros((0,), device=image.device)
        labels = torch.zeros((0,), dtype=torch.long, device=image.device)
    else:
        ti, ly, lx = idx[:, 0], idx[:, 1], idx[:, 2]
        gy = ty[ti] * tile_size + ly
        gx = tx[ti] * tile_size + lx
        in_b = (gy < H4) & (gx < W4)
        ti, ly, lx, gy, gx = ti[in_b], ly[in_b], lx[in_b], gy[in_b], gx[in_b]

        scores = comb_score[ti, ly, lx]
        labels = cls_idx[ti, ly, lx]
        ltrb = reg_b[ti, :, ly, lx]
        cx = (gx.float() + 0.5) * stride
        cy = (gy.float() + 0.5) * stride
        x1 = (cx - ltrb[:, 0] * stride).clamp(0.0, float(W4 * stride))
        y1 = (cy - ltrb[:, 1] * stride).clamp(0.0, float(H4 * stride))
        x2 = (cx + ltrb[:, 2] * stride).clamp(0.0, float(W4 * stride))
        y2 = (cy + ltrb[:, 3] * stride).clamp(0.0, float(H4 * stride))
        boxes = torch.stack([x1, y1, x2, y2], dim=1)
        valid_b = (x2 - x1 >= 2.0) & (y2 - y1 >= 2.0)
        boxes, scores, labels = boxes[valid_b], scores[valid_b], labels[valid_b]
        if boxes.shape[0] > 0:
            if boxes.shape[0] > 500:
                tk = torch.topk(scores, 500).indices
                boxes, scores, labels = boxes[tk], scores[tk], labels[tk]
            keep = nms(boxes, scores, iou_threshold=nms_iou)[:max_dets]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

    if is_cuda:
        torch.cuda.synchronize()
    t4 = time.perf_counter()

    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "active_tiles": active_tiles,
        "tile_max": tile_max,
        "n_active_tiles": n_active,
        "n_total_tiles": n_total,
        "active_tile_ratio": float(n_active / n_total),
        "s2_ms": (t1 - t0) * 1000.0,
        "gather_ms": (t2 - t1) * 1000.0,
        "p2_ms": (t3 - t2) * 1000.0,
        "decode_ms": (t4 - t3) * 1000.0,
        "p2_gflops": model.estimate_p2_gflops(H4, W4, n_active, tile_size, halo),
    }
