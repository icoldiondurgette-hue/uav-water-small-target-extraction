#!/usr/bin/env python3
"""
Distillation Targets & Losses for Exp2 (S1 / S2 / S3):
  - L_GT    : exact repo annotation loss (act focal BCE + obj focal BCE + cls focal BCE + 2.0 * GIoU LTRB)
  - L_feat  : average Smooth L1 over F_fg and F_bg between student and frozen teacher
  - L_actKD : BCE with logits against teacher soft active probability sigmoid(t_act_logits)
  - L_keep  : Block-level small-target retention loss:
      * Decode teacher full-frame dense P2 predictions retaining original P2 grid cell (gy, gx)
      * Greedy 1-to-1 match against GT boxes requiring SAME CLASS and IoU >= 0.50 (sorted by score desc)
      * Keep matched GT boxes with scaled 1024x768 area <= 1,024 px^2
      * Map each matched prediction's original P2 grid cell (gy, gx) to core tile (ty=gy//32, tx=gx//32)
      * Deduplicate multiple qualifying predictions in the same (batch_i, ty, tx) tile
      * Compute student tile logit z = max_pool2d(s_act_logits, 32, 32)
      * S2: w = 1.0 for all qualifying positive tiles
      * S3: w = 3.0 if sigmoid(z.detach()) < 0.60 else 1.0 (detached!)
      * L_keep = sum(w * softplus(-z)) / sum(w) (returns 0 if no qualifying positive tiles)
  - Total loss (S2/S3): L_GT + w_feat * L_feat + w_actkd * L_actKD + w_keep * L_keep
    Default starting weights: w_feat=0.25, w_actkd=0.10, w_keep=0.25
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms

from train_eval_exp1_closedloop import compute_det_loss
from s4_observability_verifier import box_iou_np


@torch.no_grad()
def decode_dense_with_grid_cells(
    obj_logits: torch.Tensor,
    reg_pred: torch.Tensor,
    cls_logits: torch.Tensor,
    stride: int = 4,
    score_thresh: float = 0.30,
    nms_iou: float = 0.50,
    max_dets: int = 100,
):
    """
    Decode full-frame dense P2 outputs for a single image (index b already sliced)
    while PRESERVING the exact originating P2 grid cell (gy, gx) for every surviving prediction.
    Returns numpy arrays: boxes [N,4], scores [N], labels [N], gy [N], gx [N].
    """
    obj_p = torch.sigmoid(obj_logits[0])  # [H4, W4]
    cls_p = torch.sigmoid(cls_logits)     # [C, H4, W4]
    reg_p = reg_pred                      # [4, H4, W4]
    H4, W4 = obj_p.shape

    cls_max, cls_idx = cls_p.max(dim=0)
    comb_score = torch.sqrt((obj_p * cls_max).clamp_min(1e-8))
    idx = torch.nonzero(comb_score >= score_thresh, as_tuple=False)
    if idx.shape[0] == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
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

    valid = (x2 - x1 >= 2.0) & (y2 - y1 >= 2.0)
    boxes, scores, labels, gy, gx = boxes[valid], scores[valid], labels[valid], gy[valid], gx[valid]
    if boxes.shape[0] == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    if boxes.shape[0] > 500:
        tk = torch.topk(scores, 500).indices
        boxes, scores, labels, gy, gx = boxes[tk], scores[tk], labels[tk], gy[tk], gx[tk]

    keep = nms(boxes, scores, iou_threshold=nms_iou)[:max_dets]
    return (
        boxes[keep].cpu().numpy().astype(np.float32),
        scores[keep].cpu().numpy().astype(np.float32),
        labels[keep].cpu().numpy().astype(np.int64),
        gy[keep].cpu().numpy().astype(np.int64),
        gx[keep].cpu().numpy().astype(np.int64),
    )


@torch.no_grad()
def match_teacher_small_tiles_for_batch(
    t_out: dict,
    gt_boxes_list: list,
    gt_labels_list: list,
    tile_size: int = 32,
    stride: int = 4,
    score_thresh: float = 0.30,
    iou_thresh: float = 0.50,
    small_area_px: float = 1024.0,
):
    """
    Build deduplicated qualifying positive tile mask [B, Gh, Gw] from teacher dense P2 predictions:
      - Same class AND IoU >= 0.50 greedy 1-to-1 matching (sorted by teacher score descending)
      - Restrict to small GT targets (scaled 1024x768 area <= 1,024 px^2)
      - Map each matched prediction's ORIGINAL P2 grid cell (gy, gx) -> core tile (ty, tx)
    Returns:
      pos_tile_mask: torch.BoolTensor [B, Gh, Gw] on t_out device
      stats: dict(n_pos_tiles, n_teacher_matched_small, n_teacher_missed_small, n_small_gt, per_img_debug)
    """
    obj_all = t_out["obj_logits"]
    reg_all = t_out["reg_pred"]
    cls_all = t_out["cls_logits"]
    B, _, H4, W4 = obj_all.shape
    Gh = math.ceil(H4 / tile_size)
    Gw = math.ceil(W4 / tile_size)

    pos_mask_np = np.zeros((B, Gh, Gw), dtype=bool)
    n_small_gt = 0
    n_matched_small = 0
    n_missed_small = 0
    per_img_debug = []

    for b in range(B):
        gboxes = gt_boxes_list[b]
        glabels = gt_labels_list[b]
        n_gt = len(gboxes)
        if n_gt == 0:
            per_img_debug.append({"matched_cells": [], "pos_tiles": [], "missed_small_boxes": []})
            continue

        areas = (gboxes[:, 2] - gboxes[:, 0]) * (gboxes[:, 3] - gboxes[:, 1])
        is_small = areas <= small_area_px
        n_small_gt += int(is_small.sum())

        pboxes, pscores, plabels, pgy, pgx = decode_dense_with_grid_cells(
            obj_all[b], reg_all[b], cls_all[b],
            stride=stride, score_thresh=score_thresh, nms_iou=0.50, max_dets=100,
        )

        # Greedy 1-to-1 matching sorted by teacher score desc, SAME CLASS & IoU >= 0.50
        matched_gt = np.zeros((n_gt,), dtype=bool)
        matched_cells = []
        if len(pscores) > 0:
            order = np.argsort(-pscores)
            for pi in order:
                pb = pboxes[pi]
                pl = int(plabels[pi])
                same_cls_idx = np.where((glabels == pl) & (~matched_gt))[0]
                if len(same_cls_idx) == 0:
                    continue
                ious = box_iou_np(pb, gboxes[same_cls_idx])
                best_rel = int(np.argmax(ious))
                if float(ious[best_rel]) >= iou_thresh:
                    gi = int(same_cls_idx[best_rel])
                    matched_gt[gi] = True
                    if bool(is_small[gi]):
                        n_matched_small += 1
                        gy_i, gx_i = int(pgy[pi]), int(pgx[pi])
                        ty = min(Gh - 1, max(0, gy_i // tile_size))
                        tx = min(Gw - 1, max(0, gx_i // tile_size))
                        pos_mask_np[b, ty, tx] = True
                        matched_cells.append({
                            "gt_idx": gi, "label": pl, "score": float(pscores[pi]),
                            "iou": float(ious[best_rel]), "gy": gy_i, "gx": gx_i,
                            "ty": ty, "tx": tx,
                            "pred_box": pboxes[pi].tolist(),
                            "gt_box": gboxes[gi].tolist(),
                        })

        missed_small_mask = is_small & (~matched_gt)
        n_missed_small += int(missed_small_mask.sum())
        pos_tiles = np.argwhere(pos_mask_np[b]).tolist()
        per_img_debug.append({
            "matched_cells": matched_cells,
            "pos_tiles": pos_tiles,
            "missed_small_boxes": gboxes[missed_small_mask].tolist() if missed_small_mask.any() else [],
        })

    pos_tile_mask = torch.from_numpy(pos_mask_np).to(obj_all.device)
    stats = {
        "n_pos_tiles": int(pos_mask_np.sum()),
        "n_teacher_matched_small": int(n_matched_small),
        "n_teacher_missed_small": int(n_missed_small),
        "n_small_gt": int(n_small_gt),
        "per_img_debug": per_img_debug,
    }
    return pos_tile_mask, stats


def compute_student_distill_loss(
    s_out: dict,
    batch_tensors: dict,
    mode: str,
    t_out: dict = None,
    pos_tile_mask: torch.Tensor = None,
    tile_size: int = 32,
    hard_prob_thresh: float = 0.60,
    hard_weight: float = 3.0,
    w_feat: float = 0.25,
    w_actkd: float = 0.10,
    w_keep: float = 0.25,
):
    """
    Compute total training loss for mode in {'S1', 'S2', 'S3'}.
    Returns (total_loss, loss_dict) where loss_dict contains float scalars and n_hard_tiles.
    """
    l_gt = compute_det_loss(s_out, batch_tensors)

    if mode == "S1":
        return l_gt, {
            "total": float(l_gt.item()),
            "l_gt": float(l_gt.item()),
            "l_feat": 0.0,
            "l_actkd": 0.0,
            "l_keep": 0.0,
            "n_pos_tiles": 0,
            "n_hard_tiles": 0,
        }

    assert t_out is not None and pos_tile_mask is not None, "S2/S3 require teacher output and pos_tile_mask"

    # Common KD 1: Average Smooth L1 on F_fg and F_bg
    l_fg = F.smooth_l1_loss(s_out["F_fg"].float(), t_out["F_fg"].detach().float())
    l_bg = F.smooth_l1_loss(s_out["F_bg"].float(), t_out["F_bg"].detach().float())
    l_feat = 0.5 * (l_fg + l_bg)

    # Common KD 2: Soft active probability BCE
    t_act_prob = torch.sigmoid(t_out["act_logits"].detach().float())
    l_actkd = F.binary_cross_entropy_with_logits(s_out["act_logits"].float(), t_act_prob)

    # Block-level supervision L_keep (runtime-identical max pooling over tile_size=32)
    s_act = s_out["act_logits"].float()  # [B, 1, H4, W4]
    _, _, H4, W4 = s_act.shape
    Gh = math.ceil(H4 / tile_size)
    Gw = math.ceil(W4 / tile_size)
    pad_b = Gh * tile_size - H4
    pad_r = Gw * tile_size - W4
    if pad_b > 0 or pad_r > 0:
        s_act_pad = F.pad(s_act, (0, pad_r, 0, pad_b), mode="constant", value=-1e4)
    else:
        s_act_pad = s_act
    tile_logits = F.max_pool2d(s_act_pad, kernel_size=tile_size, stride=tile_size)[:, 0]  # [B, Gh, Gw]

    n_pos_tiles = int(pos_tile_mask.sum().item())
    n_hard_tiles = 0
    if n_pos_tiles == 0:
        l_keep = s_act.sum() * 0.0
    else:
        z_pos = tile_logits[pos_tile_mask]  # [N_pos]
        with torch.no_grad():
            hard_mask = torch.sigmoid(z_pos.detach()) < hard_prob_thresh
            n_hard_tiles = int(hard_mask.sum().item())
            if mode == "S3":
                weights = torch.where(
                    hard_mask,
                    torch.full_like(z_pos, float(hard_weight)),
                    torch.ones_like(z_pos),
                )
            else:  # S2 uniform weight = 1
                weights = torch.ones_like(z_pos)
        l_keep = (weights * F.softplus(-z_pos)).sum() / weights.sum()

    total = l_gt + w_feat * l_feat + w_actkd * l_actkd + w_keep * l_keep
    return total, {
        "total": float(total.item()),
        "l_gt": float(l_gt.item()),
        "l_feat": float(l_feat.item()),
        "l_actkd": float(l_actkd.item()),
        "l_keep": float(l_keep.item()),
        "n_pos_tiles": n_pos_tiles,
        "n_hard_tiles": n_hard_tiles,
    }
