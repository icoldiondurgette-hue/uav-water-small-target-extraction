#!/usr/bin/env python3
"""
Module 1 Three-Group Controlled Ablation Models:
  - v0_base     : SegFormer-B0 (mit-b0) + UNet-style shallow skip + FarSeg++ + WaSR + M_act
  - v1_freq     : Same as v0_base, replacing ONLY P2 (1/4) shallow-deep fusion with official FreqFusion (TPAMI 2024)
  - v2_lrformer : Same as v0_base, replacing ONLY shared encoder with official LRFormer-T (TPAMI 2025)

Also supports optional 5-channel structured 4D mmWave Radar physical prior gating:
  M_geo = [comp_height, comp_velocity, power, V_valid, P_conf]
where gating ONLY acts on V_valid==1 weighted by P_conf (never suppresses weak-echo/uncovered targets).
"""
import importlib.util
import os
import sys
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel

DEFAULT_REPO_ROOT = "/tmp/m1_ablation/repos"


def _resolve_repo_file(rel_path: str) -> str:
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "repos", rel_path),
        os.path.join(DEFAULT_REPO_ROOT, rel_path),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find official repo file {rel_path} in {candidates}")


def _load_official_freqfusion_cls():
    """Load official FreqFusion class from Linwei-Chen/FreqFusion, silencing stray debug prints in fallback carafe."""
    ff_path = _resolve_repo_file("FreqFusion/FreqFusion.py")
    with open(ff_path, "r", encoding="utf-8") as f:
        src = f.read()
    # Silence two debug print lines in pure-PyTorch carafe fallback
    src = src.replace("print('x', x.shape)", "pass")
    src = src.replace("print('normed_mask', normed_mask.shape)", "pass")
    mod = types.ModuleType("official_freqfusion_mod")
    exec(compile(src, ff_path, "exec"), mod.__dict__)
    return mod.FreqFusion


def _load_official_lrformer_cls():
    """Load official LRFormer backbone from yuhuan-wu/LRFormer without requiring mmcv/mmseg C++ builds."""
    lrf_path = _resolve_repo_file("LRFormer/mmseg/models/backbones/lrformer.py")

    # Minimal pure-PyTorch shims for mmseg/mmengine/mmcv decorators and init helpers
    class _DummyReg:
        def register_module(self, *args, **kwargs):
            def _dec(cls):
                return cls
            return _dec

    class _BaseModule(nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()
            self.init_cfg = init_cfg

    def _trunc_normal_init(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, bias=0.0):
        nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

    def _constant_init(module, val, bias=0.0):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.constant_(module.weight, val)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, bias)

    def _build_norm_layer(cfg, num_features, postfix=""):
        ntype = cfg.get("type", "BN") if isinstance(cfg, dict) else "BN"
        if ntype in ("BN", "SyncBN", "BN2d"):
            return f"bn{postfix}", nn.BatchNorm2d(num_features)
        if ntype == "LN":
            return f"ln{postfix}", nn.LayerNorm(num_features)
        return f"bn{postfix}", nn.BatchNorm2d(num_features)

    # Inject lightweight stub modules only if real ones aren't installed
    stubs = {}
    def _ensure_stub(name, attrs):
        if name not in sys.modules:
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[name] = m
            stubs[name] = m

    _ensure_stub("mmseg", {})
    _ensure_stub("mmseg.models", {})
    _ensure_stub("mmseg.models.builder", {"BACKBONES": _DummyReg()})
    _ensure_stub("mmengine", {})
    _ensure_stub("mmengine.model", {"BaseModule": _BaseModule, "ModuleList": nn.ModuleList})
    _ensure_stub(
        "mmengine.model.weight_init",
        {
            "constant_init": _constant_init,
            "trunc_normal_": nn.init.trunc_normal_,
            "trunc_normal_init": _trunc_normal_init,
        },
    )
    _ensure_stub("mmengine.runner", {"CheckpointLoader": object})
    _ensure_stub("mmengine.logging", {"print_log": lambda *a, **k: None})
    _ensure_stub("mmcv", {})
    _ensure_stub("mmcv.cnn", {"get_model_complexity_info": None, "build_norm_layer": _build_norm_layer})

    spec = importlib.util.spec_from_file_location("official_lrformer_mod", lrf_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LRFormer


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SegFormerB0Encoder(nn.Module):
    """HuggingFace SegFormer-B0 (nvidia/mit-b0) 4-stage encoder -> [32, 64, 160, 256]."""
    out_channels = [32, 64, 160, 256]

    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            self.net = SegformerModel.from_pretrained("nvidia/mit-b0")
        else:
            from transformers import SegformerConfig
            cfg = SegformerConfig(
                num_channels=3,
                num_encoder_blocks=4,
                depths=[2, 2, 2, 2],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[32, 64, 160, 256],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
            )
            self.net = SegformerModel(cfg)

    def forward(self, x):
        out = self.net(pixel_values=x, output_hidden_states=True, return_dict=True)
        return list(out.hidden_states)  # [1/4, 1/8, 1/16, 1/32]


class LRFormerTEncoder(nn.Module):
    """Official LRFormer-T (IEEE TPAMI 2025) 4-stage encoder -> [48, 96, 240, 384]."""
    out_channels = [48, 96, 240, 384]

    def __init__(self, pretrained=True):
        super().__init__()
        LRFormerCls = _load_official_lrformer_cls()
        self.net = LRFormerCls(
            img_size=512,
            patch_size=4,
            in_chans=3,
            embed_dims=[48, 96, 240, 384],
            num_heads=[2, 4, 10, 16],
            mlp_ratios=[8, 8, 4, 4],
            depths=[2, 2, 6, 3],
            q_pooled_sizes=[16, 16, 16, 16],
            q_conv=False,
            use_ls=True,
            extra_act=False,
            drop_path_rate=0.1,
        )
        if pretrained:
            try:
                from huggingface_hub import hf_hub_download
                ckpt_path = hf_hub_download(repo_id="yuhuan-wu/LRFormer-Models", filename="lrformer_tiny.pth")
                sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(sd, dict):
                    sd = sd.get("state_dict", sd.get("model", sd))
                cleaned = {}
                for k, v in sd.items():
                    nk = k[9:] if k.startswith("backbone.") else k
                    cleaned[nk] = v
                missing, unexpected = self.net.load_state_dict(cleaned, strict=False)
                print(
                    f"[LRFormer-T] Loaded ImageNet-1K pretrained weights ({ckpt_path}) | "
                    f"missing={len(missing)}, unexpected={len(unexpected)}",
                    flush=True,
                )
            except Exception as e:
                print(f"[LRFormer-T] Pretrained download/load warning (continuing from scratch): {e}", flush=True)

    def forward(self, x):
        return self.net.forward_features(x)


class ConfidenceRadarGate(nn.Module):
    """
    Confidence-weighted physical prior gate for M_geo = [h, v, power, V_valid, P_conf].
    Strictly preserves visual foreground features in weak-echo/uncovered zones (V_valid == 0).
    """
    def __init__(self, dim=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, fg_feat, radar5):
        h, w = fg_feat.shape[-2:]
        r_phys = F.interpolate(radar5[:, :3], size=(h, w), mode="bilinear", align_corners=False)
        r_valid = F.interpolate(radar5[:, 3:4], size=(h, w), mode="nearest")
        r_conf = F.interpolate(radar5[:, 4:5], size=(h, w), mode="bilinear", align_corners=False)
        r_emb = self.enc(r_phys)
        g = torch.sigmoid(self.gate(r_emb))
        weight = (r_valid > 0.5).to(fg_feat.dtype) * r_conf
        return fg_feat + weight * (g * r_emb)


class FarSegSoftModulation(nn.Module):
    """FarSeg++ (IEEE TPAMI 2023) lightweight channel-wise foreground-scene soft relation modulation."""
    def __init__(self, dim=64):
        super().__init__()
        self.scene_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )
        self.fg_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.refine = ConvBNReLU(dim, dim, k=3, p=1)

    def forward(self, fg_feat, bg_feat):
        # Global scene context vector from retained background branch
        u_bg = bg_feat.mean(dim=(-2, -1))  # [B, C]
        scene_w = self.scene_proj(u_bg).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        rel = torch.sigmoid(self.fg_proj(fg_feat) * scene_w)
        # Residual soft modulation: suppresses background false positives without hard-killing tiny buoys
        return self.refine(fg_feat * (0.5 + rel))


class Module1DualBranchNet(nn.Module):
    """
    Unified Module 1 Patent Architecture (S2: Retain Background + Foreground Primary + M_act Head):
      - variant='v0_base'     : SegFormer-B0 + UNet-skip + FarSeg++
      - variant='v1_freq'     : SegFormer-B0 + FreqFusion at P2 (1/4) skip + FarSeg++
      - variant='v2_lrformer' : LRFormer-T   + UNet-skip + FarSeg++
    """
    def __init__(
        self,
        variant: str = "v0_base",
        num_classes: int = 6,
        dim: int = 64,
        use_radar_gate: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()
        self.variant = variant
        self.num_classes = num_classes
        self.use_radar_gate = use_radar_gate

        if variant in ("v0_base", "v1_freq"):
            self.encoder = SegFormerB0Encoder(pretrained=pretrained)
        elif variant == "v2_lrformer":
            self.encoder = LRFormerTEncoder(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        c1, c2, c3, c4 = self.encoder.out_channels
        self.lat1 = ConvBNReLU(c1, dim, k=1, p=0)  # 1/4 (P2 shallow)
        self.lat2 = ConvBNReLU(c2, dim, k=1, p=0)  # 1/8
        self.lat3 = ConvBNReLU(c3, dim, k=1, p=0)  # 1/16
        self.lat4 = ConvBNReLU(c4, dim, k=1, p=0)  # 1/32

        # Retained Background Auxiliary Branch (deep global semantics, low-weight retained)
        self.bg_fuse = nn.Sequential(
            ConvBNReLU(dim * 3, dim, k=3, p=1),
            ConvBNReLU(dim, dim, k=3, p=1),
        )

        # Foreground Primary Branch (U-Net top-down shallow skip)
        self.fg_up3 = ConvBNReLU(dim * 2, dim, k=3, p=1)  # 1/16
        self.fg_up2 = ConvBNReLU(dim * 2, dim, k=3, p=1)  # 1/8

        if variant == "v1_freq":
            FreqFusionCls = _load_official_freqfusion_cls()
            self.p2_freqfusion = FreqFusionCls(
                hr_channels=dim,
                lr_channels=dim,
                compressed_channels=dim // 2,
                lowpass_kernel=5,
                highpass_kernel=3,
                up_group=1,
                feature_resample=True,
                comp_feat_upsample=True,
                use_high_pass=True,
                use_low_pass=True,
            )
            self.fg_up1 = ConvBNReLU(dim, dim, k=3, p=1)
        else:
            self.p2_freqfusion = None
            self.fg_up1 = ConvBNReLU(dim * 2, dim, k=3, p=1)

        self.radar_gate = ConfidenceRadarGate(dim=dim) if use_radar_gate else None
        self.farseg_mod = FarSegSoftModulation(dim=dim)

        # Heads: primary F_fg + low-weight retained F_bg
        self.seg_head = nn.Sequential(
            ConvBNReLU(dim * 2, dim, k=3, p=1),
            nn.Dropout2d(0.1),
            nn.Conv2d(dim, num_classes, kernel_size=1),
        )
        # Lightweight S2 Active Mask (M_act) saliency head
        self.act_head = nn.Sequential(
            ConvBNReLU(dim, dim // 2, k=3, p=1),
            nn.Conv2d(dim // 2, 1, kernel_size=1),
        )

    def forward(self, image: torch.Tensor, radar5: torch.Tensor = None):
        H, W = image.shape[-2:]
        s1, s2, s3, s4 = self.encoder(image)
        p1 = self.lat1(s1)  # 1/4
        p2 = self.lat2(s2)  # 1/8
        p3 = self.lat3(s3)  # 1/16
        p4 = self.lat4(s4)  # 1/32

        # 1. Retained Background Global Auxiliary Branch (low-weight preserved)
        b2 = p2
        b3 = F.interpolate(p3, size=b2.shape[-2:], mode="bilinear", align_corners=False)
        b4 = F.interpolate(p4, size=b2.shape[-2:], mode="bilinear", align_corners=False)
        f_bg_1_8 = self.bg_fuse(torch.cat([b2, b3, b4], dim=1))
        f_bg = F.interpolate(f_bg_1_8, size=p1.shape[-2:], mode="bilinear", align_corners=False)

        # 2. Foreground Primary Branch (U-Net shallow skip; v1_freq swaps ONLY 1/8->1/4 P2 fusion)
        u3 = self.fg_up3(torch.cat([p3, F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        u2 = self.fg_up2(torch.cat([p2, F.interpolate(u3, size=p2.shape[-2:], mode="bilinear", align_corners=False)], dim=1))

        if self.p2_freqfusion is not None:
            # Official FreqFusion expects fp32 stability for grid_sample/unfold masks
            with torch.amp.autocast("cuda", enabled=False):
                _, hr_out, lr_up = self.p2_freqfusion(hr_feat=p1.float(), lr_feat=u2.float())
                f_fg_raw = (hr_out + lr_up).to(p1.dtype)
            f_fg = self.fg_up1(f_fg_raw)
        else:
            u2_up = F.interpolate(u2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
            f_fg = self.fg_up1(torch.cat([p1, u2_up], dim=1))

        # 3. Confidence-weighted 4D Radar Physical Prior Gate (Stage B)
        if self.radar_gate is not None and radar5 is not None:
            f_fg = self.radar_gate(f_fg, radar5)

        # 4. FarSeg++ Soft Foreground-Scene Modulation
        f_fg = self.farseg_mod(f_fg, f_bg)

        # 5. Outputs: Seg logits (FG primary + 0.3 * retained BG) & S2 Active Mask logits
        seg_in = torch.cat([f_fg, 0.3 * f_bg], dim=1)
        seg_logits = F.interpolate(self.seg_head(seg_in), size=(H, W), mode="bilinear", align_corners=False)
        act_logits = F.interpolate(self.act_head(f_fg), size=(H, W), mode="bilinear", align_corners=False)

        return {
            "seg_logits": seg_logits,
            "act_logits": act_logits,
            "F_fg": f_fg,
            "F_bg": f_bg,
        }


def wasr_separation_loss(f_fg: torch.Tensor, fg_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """
    WaSR-style water-vs-obstacle semantic separation loss at 1/4 feature scale:
    pushes foreground obstacle feature prototype away from water/background prototype.
    """
    h, w = f_fg.shape[-2:]
    fg_ds = F.interpolate(fg_mask.unsqueeze(1), size=(h, w), mode="nearest")[:, 0] > 0.5
    val_ds = F.interpolate(valid_mask.unsqueeze(1), size=(h, w), mode="nearest")[:, 0] > 0.5
    bg_ds = (~fg_ds) & val_ds
    fg_ds = fg_ds & val_ds

    feat = F.normalize(f_fg.float(), dim=1)
    losses = []
    for b in range(feat.shape[0]):
        if fg_ds[b].sum() < 4 or bg_ds[b].sum() < 16:
            continue
        mu_fg = feat[b][:, fg_ds[b]].mean(dim=1)
        mu_bg = feat[b][:, bg_ds[b]].mean(dim=1)
        cos_sim = F.cosine_similarity(mu_fg.unsqueeze(0), mu_bg.unsqueeze(0)).squeeze(0)
        losses.append(F.relu(cos_sim + 0.1))
    if not losses:
        return f_fg.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def compute_m1_loss(out, mask, fg, valid, stage="lars"):
    seg_logits = out["seg_logits"].float()
    act_logits = out["act_logits"][:, 0].float()

    # 1. Cross-Entropy (matching seg_benchmark LaRS 6-class weights: [1.0, 1.0, 1.2, 3.0, 6.0, 6.0])
    if stage == "lars":
        cls_w = seg_logits.new_tensor([1.0, 1.0, 1.2, 3.0, 6.0, 6.0])
        l_ce = F.cross_entropy(seg_logits, mask, weight=cls_w, ignore_index=255)
        probs = F.softmax(seg_logits, dim=1)
        # Multi-class Dice (matching train_eval_segformer_lars_multiclass.py)
        valid_b = mask != 255
        safe_t = torch.where(valid_b, mask, torch.zeros_like(mask))
        oh = F.one_hot(safe_t, num_classes=6).permute(0, 3, 1, 2).float() * valid_b.unsqueeze(1).float()
        p_v = probs * valid_b.unsqueeze(1).float()
        inter_mc = (p_v * oh).sum(dim=(0, 2, 3))
        denom_mc = p_v.sum(dim=(0, 2, 3)) + oh.sum(dim=(0, 2, 3))
        present = oh.sum(dim=(0, 2, 3)) > 0
        l_dice = (1.0 - ((2.0 * inter_mc[present] + 1e-5) / (denom_mc[present] + 1e-5)).mean()) if present.any() else l_ce * 0.0
    else:
        l_ce = F.cross_entropy(seg_logits, mask)
        fg_prob = F.softmax(seg_logits, dim=1)[:, 1].clamp(1e-5, 1.0 - 1e-5)
        v = valid.float()
        inter = (fg_prob * fg * v).sum(dim=(1, 2))
        denom = (fg_prob * v).sum(dim=(1, 2)) + (fg * v).sum(dim=(1, 2)) + 1.0
        l_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()

    v = valid.float()

    # 3. WaSR semantic separation loss
    l_wasr = wasr_separation_loss(out["F_fg"], fg, valid)

    # 4. S2 Active Mask high-recall focal BCE loss (pos_weight=3.0 so tiny buoys enter M_act)
    bce_raw = F.binary_cross_entropy_with_logits(act_logits, fg, reduction="none", pos_weight=act_logits.new_tensor(3.0))
    pt = torch.exp(-F.binary_cross_entropy_with_logits(act_logits, fg, reduction="none"))
    l_act = (((1.0 - pt) ** 1.5) * bce_raw * v).sum() / v.sum().clamp_min(1.0)

    total = l_ce + 0.5 * l_dice + 0.25 * l_wasr + 0.5 * l_act
    return total, {"ce": float(l_ce.detach()), "dice": float(l_dice.detach()), "wasr": float(l_wasr.detach()), "act": float(l_act.detach())}


def build_m1_model(variant="v0_base", num_classes=6, use_radar_gate=False, pretrained=True):
    return Module1DualBranchNet(
        variant=variant,
        num_classes=num_classes,
        dim=64,
        use_radar_gate=use_radar_gate,
        pretrained=pretrained,
    )
