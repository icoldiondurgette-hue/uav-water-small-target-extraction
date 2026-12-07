#!/usr/bin/env python3
"""
Experiment 1 Core Model:
  v0_base (SegFormer-B0 + UNet-skip + FarSeg++) + High-Res P2 Decoupled Detector Head
Supporting TWO mathematically equivalent execution paths with the EXACT SAME weights:
  1. forward_dense(...)        : Runs full-frame P2 decoupled conv towers on entire H/4 x W/4 grid.
  2. forward_block_sparse(...) : Maps S2 active mask M_act (+ S4 cross-frame feedback tiles) into
                                 padded local feature blocks [N_active, C, tile+2h, tile+2h],
                                 genuinely skipping P2 convs & box decoding on empty pure water!
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class FarSegSoftModulation(nn.Module):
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
        u_bg = bg_feat.mean(dim=(-2, -1))
        scene_w = self.scene_proj(u_bg).unsqueeze(-1).unsqueeze(-1)
        rel = torch.sigmoid(self.fg_proj(fg_feat) * scene_w)
        return self.refine(fg_feat * (0.5 + rel))


class ConfidenceRadarGate(nn.Module):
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


class P2DecoupledHead(nn.Module):
    """
    TSCODE-style high-resolution P2 (stride=4) anchor-free decoupled detection head:
      - Loc tower (FG-dominant): 4x Conv3x3 on F_fg -> objectness/center heatmap + LTRB box regression
      - Cls tower (FG + neighbor BG aux): 4x Conv3x3 on cat([F_fg, 0.3*F_bg]) -> class logits
    Designed so the EXACT same weights run identically on full-frame [B, C, H4, W4]
    OR on sparse active padded blocks [N_active, C, tile+2h, tile+2h].
    """
    def __init__(self, in_dim=64, head_dim=128, num_classes=7, num_convs=4):
        super().__init__()
        self.num_classes = num_classes
        loc_layers = [ConvBNReLU(in_dim, head_dim, k=3, p=1)]
        cls_layers = [ConvBNReLU(in_dim * 2, head_dim, k=3, p=1)]
        for _ in range(num_convs - 1):
            loc_layers.append(ConvBNReLU(head_dim, head_dim, k=3, p=1))
            cls_layers.append(ConvBNReLU(head_dim, head_dim, k=3, p=1))
        self.loc_tower = nn.Sequential(*loc_layers)
        self.cls_tower = nn.Sequential(*cls_layers)

        self.obj_pred = nn.Conv2d(head_dim, 1, kernel_size=1)
        self.reg_pred = nn.Conv2d(head_dim, 4, kernel_size=1)  # normalized (l, t, r, b) in P2 pixels
        self.cls_pred = nn.Conv2d(head_dim, num_classes, kernel_size=1)

        # Focal prior bias init for stable training + positive box size init (avoid dying ReLU!)
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.obj_pred.bias, prior_bias)
        nn.init.constant_(self.cls_pred.bias, prior_bias)
        nn.init.constant_(self.reg_pred.bias, 2.5)

    def forward(self, f_fg, f_bg):
        loc_f = self.loc_tower(f_fg)
        cls_f = self.cls_tower(torch.cat([f_fg, 0.3 * f_bg], dim=1))
        obj = self.obj_pred(loc_f)
        reg = F.softplus(self.reg_pred(loc_f)) + 0.5
        cls = self.cls_pred(cls_f)
        return obj, reg, cls


class V0BaseClosedLoopDetector(nn.Module):
    """
    Unified S2 (v0_base) + S3 (P2 Decoupled Head) model supporting:
      - Dense P2 inference
      - True Block-Sparse P2 inference with halo padding
    """
    def __init__(
        self,
        num_classes: int = 7,
        dim: int = 64,
        head_dim: int = 128,
        head_convs: int = 4,
        use_radar_gate: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.stride = 4
        self.use_radar_gate = use_radar_gate

        from transformers import SegformerConfig, SegformerModel

        if pretrained:
            self.encoder = SegformerModel.from_pretrained("nvidia/mit-b0")
        else:
            cfg = SegformerConfig(
                num_channels=3, num_encoder_blocks=4, depths=[2, 2, 2, 2],
                sr_ratios=[8, 4, 2, 1], hidden_sizes=[32, 64, 160, 256],
                patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
            )
            self.encoder = SegformerModel(cfg)

        c1, c2, c3, c4 = 32, 64, 160, 256
        self.lat1 = ConvBNReLU(c1, dim, k=1, p=0)
        self.lat2 = ConvBNReLU(c2, dim, k=1, p=0)
        self.lat3 = ConvBNReLU(c3, dim, k=1, p=0)
        self.lat4 = ConvBNReLU(c4, dim, k=1, p=0)

        self.bg_fuse = nn.Sequential(
            ConvBNReLU(dim * 3, dim, k=3, p=1),
            ConvBNReLU(dim, dim, k=3, p=1),
        )
        self.fg_up3 = ConvBNReLU(dim * 2, dim, k=3, p=1)
        self.fg_up2 = ConvBNReLU(dim * 2, dim, k=3, p=1)
        self.fg_up1 = ConvBNReLU(dim * 2, dim, k=3, p=1)

        self.radar_gate = ConfidenceRadarGate(dim=dim) if use_radar_gate else None
        self.farseg_mod = FarSegSoftModulation(dim=dim)

        # Lightweight S2 Active Mask head at 1/4 scale
        self.act_head = nn.Sequential(
            ConvBNReLU(dim, dim // 2, k=3, p=1),
            nn.Conv2d(dim // 2, 1, kernel_size=1),
        )
        nn.init.constant_(self.act_head[-1].bias, -2.5)

        # High-resolution P2 Decoupled Detection Head (4x 128ch loc + 4x 128ch cls)
        self.p2_head = P2DecoupledHead(
            in_dim=dim, head_dim=head_dim, num_classes=num_classes, num_convs=head_convs
        )
        self.dim = dim
        self.head_dim = head_dim
        self.head_convs = head_convs

    def estimate_p2_gflops(self, h4: int, w4: int, n_active_tiles: int = None, tile_size: int = 32, halo: int = 4) -> float:
        """Exact analytical GFLOPs (2*MACs) of P2DecoupledHead for dense vs block-sparse."""
        c, hd, k, nc = self.dim, self.head_dim, self.num_classes, self.head_convs
        macs_per_px = (
            9 * (c * hd + (nc - 1) * hd * hd) + hd * 5
            + 9 * (2 * c * hd + (nc - 1) * hd * hd) + hd * k
        )
        px = (h4 * w4) if n_active_tiles is None else (n_active_tiles * (tile_size + 2 * halo) ** 2)
        return float(2.0 * macs_per_px * px / 1e9)

    def forward_s2(self, image: torch.Tensor, radar5: torch.Tensor = None):
        enc_out = self.encoder(pixel_values=image, output_hidden_states=True, return_dict=True)
        s1, s2, s3, s4 = enc_out.hidden_states
        p1 = self.lat1(s1)  # 1/4
        p2 = self.lat2(s2)  # 1/8
        p3 = self.lat3(s3)  # 1/16
        p4 = self.lat4(s4)  # 1/32

        b2 = p2
        b3 = F.interpolate(p3, size=b2.shape[-2:], mode="bilinear", align_corners=False)
        b4 = F.interpolate(p4, size=b2.shape[-2:], mode="bilinear", align_corners=False)
        f_bg = F.interpolate(self.bg_fuse(torch.cat([b2, b3, b4], dim=1)), size=p1.shape[-2:], mode="bilinear", align_corners=False)

        u3 = self.fg_up3(torch.cat([p3, F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        u2 = self.fg_up2(torch.cat([p2, F.interpolate(u3, size=p2.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        f_fg = self.fg_up1(torch.cat([p1, F.interpolate(u2, size=p1.shape[-2:], mode="bilinear", align_corners=False)], dim=1))

        if self.radar_gate is not None and radar5 is not None:
            f_fg = self.radar_gate(f_fg, radar5)
        f_fg = self.farseg_mod(f_fg, f_bg)
        act_logits = self.act_head(f_fg)  # [B, 1, H/4, W/4]
        return f_fg, f_bg, act_logits

    def forward(self, image: torch.Tensor, radar5: torch.Tensor = None):
        """Standard full-frame dense forward (used for training and Mode 1 dense baseline)."""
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
    def forward_block_sparse(
        self,
        image: torch.Tensor,
        radar5: torch.Tensor = None,
        act_thresh: float = 0.15,
        tile_size: int = 32,
        halo: int = 4,
        dilate_tiles: int = 0,
        feedback_tile_mask: torch.Tensor = None,
        force_full: bool = False,
        score_thresh: float = 0.25,
        max_dets: int = 100,
    ):
        """
        TRUE block-sparse execution (B=1):
          1. Run lightweight S2 (v0_base) -> F_fg, F_bg, act_prob [1, 1, H4, W4]
          2. Pool act_prob into tile grid [Gh, Gw], apply act_thresh, OR with feedback_tile_mask
          3. Extract ONLY active tiles with halo padding -> [N_act, C, tile+2h, tile+2h]
          4. Run P2DecoupledHead ONLY on those N_act blocks (genuinely skipping blank water convs!)
          5. Decode boxes ONLY from active blocks and map back to full image coordinates.
        """
        import time as _time
        assert image.shape[0] == 1, "Block-sparse inference expects batch size 1"
        t_s2_0 = _time.perf_counter()
        f_fg, f_bg, act_logits = self.forward_s2(image, radar5)
        if image.is_cuda:
            torch.cuda.synchronize()
        t_s2_ms = (_time.perf_counter() - t_s2_0) * 1000.0

        t_p2_0 = _time.perf_counter()
        _, C, H4, W4 = f_fg.shape
        act_prob = torch.sigmoid(act_logits)  # [1, 1, H4, W4]

        Gh = math.ceil(H4 / tile_size)
        Gw = math.ceil(W4 / tile_size)
        pad_b = Gh * tile_size - H4
        pad_r = Gw * tile_size - W4

        if force_full:
            active_tiles = torch.ones((Gh, Gw), dtype=torch.bool, device=image.device)
        else:
            ap_pad = F.pad(act_prob, (0, pad_r, 0, pad_b), mode="constant", value=0.0)
            tile_max = F.max_pool2d(ap_pad, kernel_size=tile_size, stride=tile_size)[0, 0]  # [Gh, Gw]
            active_tiles = tile_max >= act_thresh
            if dilate_tiles > 0 and active_tiles.any():
                k = 2 * dilate_tiles + 1
                active_tiles = F.max_pool2d(
                    active_tiles.float()[None, None], kernel_size=k, stride=1, padding=dilate_tiles
                )[0, 0] > 0.5
            if feedback_tile_mask is not None:
                active_tiles = active_tiles | feedback_tile_mask.to(image.device)

        n_total_tiles = Gh * Gw
        active_coords = torch.nonzero(active_tiles, as_tuple=False)  # [N_act, 2] (ty, tx)
        n_active = int(active_coords.shape[0])

        if n_active == 0:
            if image.is_cuda:
                torch.cuda.synchronize()
            t_p2_ms = (_time.perf_counter() - t_p2_0) * 1000.0
            empty_boxes = torch.zeros((0, 4), device=image.device)
            empty_scores = torch.zeros((0,), device=image.device)
            empty_labels = torch.zeros((0,), dtype=torch.long, device=image.device)
            return {
                "boxes": empty_boxes,
                "scores": empty_scores,
                "labels": empty_labels,
                "active_tiles": active_tiles,
                "active_tile_ratio": 0.0,
                "n_active_tiles": 0,
                "n_total_tiles": n_total_tiles,
                "act_prob": act_prob[0, 0],
                "s2_ms": t_s2_ms,
                "p2_ms": t_p2_ms,
                "p2_gflops": 0.0,
            }

        # Pad F_fg and F_bg for clean halo-padded tile extraction using unfold (zero Python loop!)
        fg_p = F.pad(f_fg, (halo, pad_r + halo, halo, pad_b + halo), mode="replicate")
        bg_p = F.pad(f_bg, (halo, pad_r + halo, halo, pad_b + halo), mode="replicate")
        blk = tile_size + 2 * halo

        # Unfold into [Gh, Gw, C, blk, blk], then index ONLY active_coords -> [N_act, C, blk, blk]
        fg_tiles = fg_p[0].unfold(1, blk, tile_size).unfold(2, blk, tile_size).permute(1, 2, 0, 3, 4)
        bg_tiles = bg_p[0].unfold(1, blk, tile_size).unfold(2, blk, tile_size).permute(1, 2, 0, 3, 4)
        ty = active_coords[:, 0]
        tx = active_coords[:, 1]
        fg_batch = fg_tiles[ty, tx].contiguous()  # [N_act, C, blk, blk]
        bg_batch = bg_tiles[ty, tx].contiguous()  # [N_act, C, blk, blk]

        # Run P2 decoupled conv towers ONLY on active blocks!
        obj_b, reg_b, cls_b = self.p2_head(fg_batch, bg_batch)

        # Crop halo back to [N_act, *, tile_size, tile_size]
        if halo > 0:
            obj_b = obj_b[:, :, halo:-halo, halo:-halo]
            reg_b = reg_b[:, :, halo:-halo, halo:-halo]
            cls_b = cls_b[:, :, halo:-halo, halo:-halo]

        # Decode candidate boxes ONLY inside active blocks
        obj_p = torch.sigmoid(obj_b[:, 0])               # [N_act, T, T]
        cls_p = torch.sigmoid(cls_b)                     # [N_act, K, T, T]
        cls_max, cls_idx = cls_p.max(dim=1)              # [N_act, T, T]
        comb_score = torch.sqrt((obj_p * cls_max).clamp_min(1e-8))

        keep = comb_score >= score_thresh
        idx = torch.nonzero(keep, as_tuple=False)        # [M, 3]: (tile_i, ly, lx)
        if idx.shape[0] == 0:
            if image.is_cuda:
                torch.cuda.synchronize()
            t_p2_ms = (_time.perf_counter() - t_p2_0) * 1000.0
            return {
                "boxes": torch.zeros((0, 4), device=image.device),
                "scores": torch.zeros((0,), device=image.device),
                "labels": torch.zeros((0,), dtype=torch.long, device=image.device),
                "active_tiles": active_tiles,
                "active_tile_ratio": float(n_active / n_total_tiles),
                "n_active_tiles": n_active,
                "n_total_tiles": n_total_tiles,
                "act_prob": act_prob[0, 0],
                "s2_ms": t_s2_ms,
                "p2_ms": t_p2_ms,
                "p2_gflops": self.estimate_p2_gflops(H4, W4, n_active, tile_size, halo),
            }

        ti, ly, lx = idx[:, 0], idx[:, 1], idx[:, 2]
        gy = ty[ti] * tile_size + ly
        gx = tx[ti] * tile_size + lx
        in_bounds = (gy < H4) & (gx < W4)
        ti, ly, lx, gy, gx = ti[in_bounds], ly[in_bounds], lx[in_bounds], gy[in_bounds], gx[in_bounds]

        scores = comb_score[ti, ly, lx]
        labels = cls_idx[ti, ly, lx]
        ltrb = reg_b[ti, :, ly, lx]  # [M, 4] in P2 pixel units

        cx = (gx.float() + 0.5) * self.stride
        cy = (gy.float() + 0.5) * self.stride
        x1 = (cx - ltrb[:, 0] * self.stride).clamp(0.0, float(W4 * self.stride))
        y1 = (cy - ltrb[:, 1] * self.stride).clamp(0.0, float(H4 * self.stride))
        x2 = (cx + ltrb[:, 2] * self.stride).clamp(0.0, float(W4 * self.stride))
        y2 = (cy + ltrb[:, 3] * self.stride).clamp(0.0, float(H4 * self.stride))
        boxes = torch.stack([x1, y1, x2, y2], dim=1)

        # Keep valid non-degenerate boxes + top-K + NMS
        valid_b = (x2 - x1 >= 2.0) & (y2 - y1 >= 2.0)
        boxes, scores, labels = boxes[valid_b], scores[valid_b], labels[valid_b]
        if boxes.shape[0] > 0:
            if boxes.shape[0] > 500:
                topk = torch.topk(scores, 500).indices
                boxes, scores, labels = boxes[topk], scores[topk], labels[topk]
            from torchvision.ops import nms
            keep_nms = nms(boxes, scores, iou_threshold=0.50)[:max_dets]
            boxes, scores, labels = boxes[keep_nms], scores[keep_nms], labels[keep_nms]

        if image.is_cuda:
            torch.cuda.synchronize()
        t_p2_ms = (_time.perf_counter() - t_p2_0) * 1000.0
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "active_tiles": active_tiles,
            "active_tile_ratio": float(n_active / n_total_tiles),
            "n_active_tiles": n_active,
            "n_total_tiles": n_total_tiles,
            "act_prob": act_prob[0, 0],
            "s2_ms": t_s2_ms,
            "p2_ms": t_p2_ms,
            "p2_gflops": self.estimate_p2_gflops(H4, W4, n_active, tile_size, halo),
        }


def decode_dense_predictions(out, score_thresh=0.25, stride=4, max_dets=100):
    """Exact same decoding logic for dense Mode 1 (B=1)."""
    obj_p = torch.sigmoid(out["obj_logits"][0, 0])  # [H4, W4]
    cls_p = torch.sigmoid(out["cls_logits"][0])     # [K, H4, W4]
    reg_p = out["reg_pred"][0]                      # [4, H4, W4]
    H4, W4 = obj_p.shape

    cls_max, cls_idx = cls_p.max(dim=0)
    comb_score = torch.sqrt((obj_p * cls_max).clamp_min(1e-8))
    idx = torch.nonzero(comb_score >= score_thresh, as_tuple=False)
    if idx.shape[0] == 0:
        return (
            torch.zeros((0, 4), device=obj_p.device),
            torch.zeros((0,), device=obj_p.device),
            torch.zeros((0,), dtype=torch.long, device=obj_p.device),
        )
    gy, gx = idx[:, 0], idx[:, 1]
    scores = comb_score[gy, gx]
    labels = cls_idx[gy, gx]
    ltrb = reg_p[:, gy, gx].t()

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
            topk = torch.topk(scores, 500).indices
            boxes, scores, labels = boxes[topk], scores[topk], labels[topk]
        from torchvision.ops import nms
        keep = nms(boxes, scores, iou_threshold=0.50)[:max_dets]
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return boxes, scores, labels
