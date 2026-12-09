#!/usr/bin/env python3
"""
Unified Evaluation Metrics for Exp2 (T / S1 / S2 / S3):
  1. COCO class-aware mAP50-95, AP50, and COCO AP_small (area <= 1024 px^2 at 1024x768, 101-pt interp)
  2. Repo internal small-target recall (<= 1,024 px^2, IoU >= 0.50, class-agnostic & class-aware) + FP/frame
  3. Small-target prediction-tile coverage & tile-skip vs P2-intrinsic miss decomposition
  4. S3 vs S2 qualitative case mining (recovered by S3 over S2; still missed by both)
"""
import math
import numpy as np
from s4_observability_verifier import box_iou_np


def _compute_ap_101(rec: np.ndarray, prec: np.ndarray) -> float:
    if len(rec) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_points = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, recall_points, side="left")
    idx = np.clip(idx, 0, len(mpre) - 1)
    return float(np.mean(mpre[idx]))


def compute_coco_class_aware_metrics(
    gt_list: list,
    pred_list: list,
    num_classes: int = 5,
    small_area_px: float = 1024.0,
):
    """
    Exact COCO-style class-aware evaluation across IoU thresholds [0.50, 0.55, ..., 0.95]:
      - mAP50-95 : mean AP over all 10 IoU thresholds and all classes with >=1 GT
      - AP50     : mean AP at IoU=0.50 over all classes with >=1 GT
      - AP_small : COCO small-area AP (area <= 1024 px^2 at 1024x768, ignoring non-small unmatched preds
                   whose box area > 1024 px^2, matching pycocotools areaRng=[0, 32^2] semantics)
    """
    iou_thrs = np.round(np.arange(0.50, 0.96, 0.05), 2)

    def _eval_area_range(max_area: float = None):
        ap_matrix = np.full((len(iou_thrs), num_classes), np.nan, dtype=np.float64)
        for c in range(num_classes):
            # Collect per-frame GTs for class c
            gt_by_frame = {}
            n_gt_valid = 0
            for fi, gt in enumerate(gt_list):
                gboxes = gt["boxes"]
                glabels = gt["labels"]
                mask = (glabels == c)
                if not np.any(mask):
                    gt_by_frame[fi] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=bool))
                    continue
                cb = gboxes[mask]
                areas = (cb[:, 2] - cb[:, 0]) * (cb[:, 3] - cb[:, 1])
                if max_area is None:
                    ignore = np.zeros((len(cb),), dtype=bool)
                else:
                    ignore = areas > max_area
                n_gt_valid += int((~ignore).sum())
                gt_by_frame[fi] = (cb, ignore)

            if n_gt_valid == 0:
                continue

            # Gather all predictions for class c
            dets = []
            for fi, pr in enumerate(pred_list):
                pboxes = pr["boxes"]
                pscores = pr["scores"]
                plabels = pr["labels"]
                mask = (plabels == c)
                if not np.any(mask):
                    continue
                for b, s in zip(pboxes[mask], pscores[mask]):
                    dets.append((float(s), fi, b))

            if len(dets) == 0:
                ap_matrix[:, c] = 0.0
                continue

            dets.sort(key=lambda x: -x[0])

            for ti, thr in enumerate(iou_thrs):
                matched = {fi: np.zeros((len(gt_by_frame[fi][0]),), dtype=bool) for fi in range(len(gt_list))}
                tp_list = []
                fp_list = []
                for sc, fi, pb in dets:
                    cb, ig = gt_by_frame[fi]
                    if len(cb) == 0:
                        if max_area is not None:
                            pa = max(0.0, pb[2] - pb[0]) * max(0.0, pb[3] - pb[1])
                            if pa > max_area:
                                continue
                        tp_list.append(0.0)
                        fp_list.append(1.0)
                        continue
                    ious = box_iou_np(pb, cb)
                    # COCO matching priority: non-ignored GTs first, then ignored GTs
                    best_j = -1
                    best_iou = thr - 1e-9
                    # First pass: non-ignored unmatched GTs
                    for j in range(len(cb)):
                        if not ig[j] and not matched[fi][j] and ious[j] >= best_iou:
                            best_iou = float(ious[j])
                            best_j = j
                    # Second pass: ignored GTs if no valid GT matched
                    if best_j < 0 and max_area is not None:
                        for j in range(len(cb)):
                            if ig[j] and ious[j] >= best_iou:
                                best_iou = float(ious[j])
                                best_j = j

                    if best_j >= 0:
                        if ig[best_j]:
                            continue  # matched to ignored large GT -> neither TP nor FP
                        matched[fi][best_j] = True
                        tp_list.append(1.0)
                        fp_list.append(0.0)
                    else:
                        if max_area is not None:
                            pa = max(0.0, pb[2] - pb[0]) * max(0.0, pb[3] - pb[1])
                            if pa > max_area:
                                continue  # unmatched pred outside small area range is ignored
                        tp_list.append(0.0)
                        fp_list.append(1.0)

                if len(tp_list) == 0:
                    ap_matrix[ti, c] = 0.0
                else:
                    tp_c = np.cumsum(tp_list)
                    fp_c = np.cumsum(fp_list)
                    rec = tp_c / max(n_gt_valid, 1)
                    prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
                    ap_matrix[ti, c] = _compute_ap_101(rec, prec)

        valid_ap = ap_matrix[~np.isnan(ap_matrix)]
        map_all = float(np.mean(valid_ap)) if len(valid_ap) > 0 else 0.0
        ap50_row = ap_matrix[0]
        ap50_valid = ap50_row[~np.isnan(ap50_row)]
        ap50 = float(np.mean(ap50_valid)) if len(ap50_valid) > 0 else 0.0
        return map_all, ap50

    map50_95, ap50 = _eval_area_range(max_area=None)
    ap_small, ap50_small = _eval_area_range(max_area=small_area_px)
    return {
        "mAP50_95": round(map50_95, 4),
        "AP50": round(ap50, 4),
        "AP_small": round(ap_small, 4),
        "AP50_small": round(ap50_small, 4),
    }


def evaluate_detection_detailed(
    gt_list: list,
    pred_list: list,
    active_tiles_list: list = None,
    dense_small_pred_tiles_list: list = None,
    tile_size: int = 32,
    stride: int = 4,
    small_area_px: float = 1024.0,
    iou_thr: float = 0.50,
    num_classes: int = 5,
):
    """
    Comprehensive evaluation combining:
      - Repo internal class-agnostic recall & small-target recall (<=1,024 px^2, IoU>=0.50)
      - Class-aware small-target recall (<=1,024 px^2, same class, IoU>=0.50)
      - FP per frame
      - Small-target tile coverage:
          * small_pred_tile_cov : fraction of dense-matched small targets whose prediction tile is selected
          * small_gt_tile_cov   : fraction of all small GT targets whose center tile is selected
      - COCO class-aware mAP50-95, AP50, AP_small
      - Flat boolean hit flags per GT for exact S3 vs S2 case mining
    """
    tp = fp = fn = 0
    sm_tp = sm_fn = 0
    cls_sm_tp = cls_sm_fn = 0
    gt_hit_flags = []
    cls_gt_hit_flags = []
    sm_flags = []
    gt_records = []  # (frame_idx, gt_idx, stem, label, area, box)

    gt_tile_hit = 0
    gt_tile_tot = 0
    pred_tile_hit = 0
    pred_tile_tot = 0

    n_frames = len(gt_list)
    for fi, (gt, pr) in enumerate(zip(gt_list, pred_list)):
        gboxes = gt["boxes"]
        glabels = gt["labels"]
        pboxes = pr["boxes"]
        pscores = pr["scores"]
        plabels = pr["labels"]

        if len(pscores) > 0:
            order = np.argsort(-pscores)
            pboxes = pboxes[order]
            pscores = pscores[order]
            plabels = plabels[order]

        # 1) Repo standard class-agnostic greedy matching
        matched_gt = np.zeros((len(gboxes),), dtype=bool)
        for pb in pboxes:
            if len(gboxes) == 0:
                fp += 1
                continue
            ious = box_iou_np(pb, gboxes)
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr and not matched_gt[best_j]:
                matched_gt[best_j] = True
                tp += 1
            else:
                fp += 1

        # 2) Class-aware greedy matching
        cls_matched_gt = np.zeros((len(gboxes),), dtype=bool)
        for pb, pl in zip(pboxes, plabels):
            if len(gboxes) == 0:
                continue
            same = np.where((glabels == int(pl)) & (~cls_matched_gt))[0]
            if len(same) == 0:
                continue
            ious = box_iou_np(pb, gboxes[same])
            best_rel = int(np.argmax(ious))
            if ious[best_rel] >= iou_thr:
                cls_matched_gt[same[best_rel]] = True

        act_tiles = active_tiles_list[fi] if active_tiles_list is not None else None
        if act_tiles is not None and hasattr(act_tiles, "cpu"):
            act_tiles = act_tiles.cpu().numpy()

        # Prediction-tile coverage (for small targets matched by this model's own dense reference)
        if act_tiles is not None and dense_small_pred_tiles_list is not None:
            for (ty, tx) in dense_small_pred_tiles_list[fi]:
                pred_tile_tot += 1
                if bool(act_tiles[ty, tx]):
                    pred_tile_hit += 1

        for j, gb in enumerate(gboxes):
            area = float(max(0.0, gb[2] - gb[0]) * max(0.0, gb[3] - gb[1]))
            is_sm = area <= small_area_px
            hit = bool(matched_gt[j])
            cls_hit = bool(cls_matched_gt[j])
            gt_hit_flags.append(hit)
            cls_gt_hit_flags.append(cls_hit)
            sm_flags.append(is_sm)
            gt_records.append({
                "frame_idx": fi,
                "gt_idx": j,
                "stem": gt.get("stem", str(fi)),
                "seq_id": gt.get("seq_id", ""),
                "label": int(glabels[j]),
                "area": round(area, 1),
                "is_small": is_sm,
                "box": [round(float(v), 1) for v in gb.tolist()],
            })
            if not hit:
                fn += 1
            if is_sm:
                if hit:
                    sm_tp += 1
                else:
                    sm_fn += 1
                if cls_hit:
                    cls_sm_tp += 1
                else:
                    cls_sm_fn += 1
                if act_tiles is not None:
                    gt_tile_tot += 1
                    cx = 0.5 * (gb[0] + gb[2]) / float(stride)
                    cy = 0.5 * (gb[1] + gb[3]) / float(stride)
                    Gh, Gw = act_tiles.shape
                    ty = min(Gh - 1, max(0, int(cy // tile_size)))
                    tx = min(Gw - 1, max(0, int(cx // tile_size)))
                    if bool(act_tiles[ty, tx]):
                        gt_tile_hit += 1

    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-6)
    sm_rec = sm_tp / max(sm_tp + sm_fn, 1)
    cls_sm_rec = cls_sm_tp / max(cls_sm_tp + cls_sm_fn, 1)
    fp_per_frame = fp / max(n_frames, 1)

    coco = compute_coco_class_aware_metrics(gt_list, pred_list, num_classes=num_classes, small_area_px=small_area_px)

    return {
        "n_frames": int(n_frames),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "gt_total": int(tp + fn),
        "recall": round(float(rec), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "fp_per_frame": round(float(fp_per_frame), 3),
        "small_total": int(sm_tp + sm_fn),
        "small_tp": int(sm_tp),
        "small_recall": round(float(sm_rec), 4),
        "small_recall_class_aware": round(float(cls_sm_rec), 4),
        "small_pred_tile_cov": round(float(pred_tile_hit / max(pred_tile_tot, 1)), 4) if pred_tile_tot > 0 else None,
        "small_pred_tile_tot": int(pred_tile_tot),
        "small_gt_tile_cov": round(float(gt_tile_hit / max(gt_tile_tot, 1)), 4) if gt_tile_tot > 0 else None,
        "mAP50_95": coco["mAP50_95"],
        "AP50": coco["AP50"],
        "AP_small": coco["AP_small"],
        "AP50_small": coco["AP50_small"],
        "gt_hit_flags": np.array(gt_hit_flags, dtype=bool),
        "cls_gt_hit_flags": np.array(cls_gt_hit_flags, dtype=bool),
        "sm_flags": np.array(sm_flags, dtype=bool),
        "gt_records": gt_records,
    }
