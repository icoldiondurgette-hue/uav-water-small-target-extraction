#!/usr/bin/env python3
"""
Unified evaluation & patent-specific metrics for Module 1 3-group ablation:
  1. Standard seg_benchmark 4 metrics (mIoU, Dice, XOR, normalized HD)
  2. LaRS 6-class per-class IoU (highlighting Buoy/Other & SmallDyn)
  3. S2 Active Mask (M_act) Small-Target Coverage & Active Area Ratio
  4. Fixed-FPR Small-Target / Weak-Echo Target Recall
  5. GPU FP16 Mean / P50 / P95 Latency Benchmark
"""
import os
import sys
import time
import cv2
import numpy as np
import torch
from scipy.spatial.distance import directed_hausdorff

BENCHMARK_ROOT = "/content/drive/MyDrive/seg_benchmark"
if os.path.isdir(BENCHMARK_ROOT) and BENCHMARK_ROOT not in sys.path:
    sys.path.insert(0, BENCHMARK_ROOT)

try:
    from metrics import compute_metrics as _ext_compute_metrics
except Exception:
    _ext_compute_metrics = None


LARS_6CLASS_NAMES = [
    "Water",
    "Sky",
    "StaticObs",
    "Boat/Ship",
    "Buoy/Other",
    "SmallDyn",
]


def compute_binary_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    """Aligns with seg_benchmark/metrics.py: returns (iou, dice, xor, hd)."""
    pred_u8 = (pred_bin > 0).astype(np.uint8)
    gt_u8 = (gt_bin > 0).astype(np.uint8)
    if _ext_compute_metrics is not None:
        return _ext_compute_metrics(pred_u8, gt_u8)

    inter = int(np.logical_and(pred_u8, gt_u8).sum())
    union = int(np.logical_or(pred_u8, gt_u8).sum())
    p_sum = int(pred_u8.sum())
    g_sum = int(gt_u8.sum())
    iou = (inter / union) if union > 0 else 1.0
    dice = (2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else 1.0
    xor = ((p_sum + g_sum - 2 * inter) / g_sum) if g_sum > 0 else (0.0 if p_sum == 0 else 1.0)

    h, w = gt_u8.shape
    diag = float(np.hypot(h, w)) + 1e-6
    p_pts = np.argwhere(pred_u8 > 0)
    g_pts = np.argwhere(gt_u8 > 0)
    if len(p_pts) == 0 and len(g_pts) == 0:
        hd = 0.0
    elif len(p_pts) == 0 or len(g_pts) == 0:
        hd = 1.0
    else:
        if len(p_pts) > 2000:
            p_pts = p_pts[np.linspace(0, len(p_pts) - 1, 2000, dtype=int)]
        if len(g_pts) > 2000:
            g_pts = g_pts[np.linspace(0, len(g_pts) - 1, 2000, dtype=int)]
        hd = max(directed_hausdorff(p_pts, g_pts)[0], directed_hausdorff(g_pts, p_pts)[0]) / diag
    return float(iou), float(dice), float(xor), float(hd)


class MultiClassConfusion:
    def __init__(self, num_classes: int = 6, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray):
        valid = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        p = pred[valid].astype(np.int64)
        t = target[valid].astype(np.int64)
        if t.size == 0:
            return
        idx = t * self.num_classes + p
        self.mat += np.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    def compute(self):
        tp = np.diag(self.mat).astype(np.float64)
        fp = self.mat.sum(axis=0) - tp
        fn = self.mat.sum(axis=1) - tp
        denom = tp + fp + fn
        ious = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)
        miou = float(np.nanmean(ious))
        pixel_acc = float(tp.sum() / max(self.mat.sum(), 1))
        return {
            "global_miou": miou,
            "pixel_acc": pixel_acc,
            "per_class_iou": [float(x) if not np.isnan(x) else 0.0 for x in ious],
        }


def make_active_mask(act_prob: np.ndarray, thresh: float = 0.15, dilate_px: int = 9) -> np.ndarray:
    """Apply loose high-recall thresholding + spatial dilation to produce M_act."""
    m = (act_prob >= thresh).astype(np.uint8)
    if dilate_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        m = cv2.dilate(m, k, iterations=1)
    return m


def evaluate_active_mask_sample(
    act_prob: np.ndarray,
    fg_mask: np.ndarray,
    small_fg_mask: np.ndarray,
    valid_mask: np.ndarray,
    thresh: float = 0.15,
    dilate_px: int = 9,
    max_small_area_ratio: float = 0.01,
):
    """
    Evaluate S2 active mask M_act on one sample:
      - active_area_ratio: % of valid pixels activated (lower = more P2 compute skipped)
      - fg_pixel_recall: % of all foreground pixels inside M_act
      - small_pixel_recall: % of small target pixels inside M_act
      - small_inst_total / hit1 / hit50: connected-component coverage of small targets
    """
    m_act = make_active_mask(act_prob, thresh=thresh, dilate_px=dilate_px)
    v = valid_mask > 0
    total_valid = max(int(v.sum()), 1)
    active_area = float((m_act[v] > 0).sum()) / total_valid

    fg_v = (fg_mask > 0) & v
    fg_tot = int(fg_v.sum())
    fg_hit = int(((m_act > 0) & fg_v).sum())

    sm_v = (small_fg_mask > 0) & v
    sm_tot = int(sm_v.sum())
    sm_hit = int(((m_act > 0) & sm_v).sum())

    # Connected component instance coverage for small targets
    h, w = fg_mask.shape
    max_area = int(h * w * max_small_area_ratio)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sm_v.astype(np.uint8), connectivity=8)
    inst_total = 0
    inst_hit1 = 0
    inst_hit50 = 0
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 4 or area > max_area:
            continue
        inst_total += 1
        comp = labels == cid
        ov = int(((m_act > 0) & comp).sum())
        if ov >= 1:
            inst_hit1 += 1
        if ov >= 0.5 * area:
            inst_hit50 += 1

    return {
        "active_area_ratio": active_area,
        "fg_hit": fg_hit,
        "fg_tot": fg_tot,
        "sm_hit": sm_hit,
        "sm_tot": sm_tot,
        "inst_total": inst_total,
        "inst_hit1": inst_hit1,
        "inst_hit50": inst_hit50,
    }


def compute_fixed_fpr_recall(
    bg_scores: np.ndarray,
    target_scores: np.ndarray,
    fpr_targets=(0.01, 0.02, 0.05),
):
    """
    Compute recall on target_scores (e.g., small targets or weak-echo radar-missed targets)
    at exact matched False Positive Rates on pure-water background pixels.
    """
    out = {}
    if bg_scores.size == 0 or target_scores.size == 0:
        for fpr in fpr_targets:
            out[f"recall@fpr{int(fpr*100):02d}"] = 0.0
            out[f"thr@fpr{int(fpr*100):02d}"] = 1.0
        return out

    for fpr in fpr_targets:
        thr = float(np.quantile(bg_scores, 1.0 - fpr))
        rec = float((target_scores >= thr).mean())
        out[f"recall@fpr{int(fpr*100):02d}"] = rec
        out[f"thr@fpr{int(fpr*100):02d}"] = thr
    return out


@torch.no_grad()
def benchmark_gpu_latency(model, sample_inputs, warmup=30, iters=200, use_fp16=True):
    """Measure synchronized CUDA latency (mean, p50, p95, fps) including full-frame S2 cost."""
    model.eval()
    device = next(model.parameters()).device
    times_ms = []

    def _run():
        if use_fp16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return model(*sample_inputs)
        return model(*sample_inputs)

    for _ in range(warmup):
        _run()
    if device.type == "cuda":
        torch.cuda.synchronize()

    for _ in range(iters):
        t0 = time.perf_counter()
        _run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / max(arr.mean(), 1e-6)),
    }
