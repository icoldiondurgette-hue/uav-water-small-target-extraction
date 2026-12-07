#!/usr/bin/env python3
"""
Experiment 1: End-to-End Block-Sparse P2 Detection + S4 Observability Cross-Frame Feedback Benchmark
Built on v0_base (SegFormer-B0 + UNet-skip + FarSeg++, 3.86M) + High-Res P2 Decoupled Head.

Evaluates 3 STRICTLY CONTROLLED inference modes with the EXACT SAME trained weights on sequential test videos:
  - Mode 1 (Full-Frame Dense P2)              : Runs P2 decoupled conv towers across entire H/4 x W/4 grid.
  - Mode 2 (Block-Sparse P2, Feedback OFF)    : Runs P2 conv towers ONLY on S2 M_act padded local feature blocks.
  - Mode 3 (Block-Sparse P2 + S4 Feedback)    : Mode 2 + S4 observability 4-state verifier + cross-frame M_act
                                                feedback injection + low-frequency periodic full-frame wakeup.

Supports:
  - --dataset waterscenes : Real sequential WaterScenes RGB + 4D mmWave Radar + 2D detection GT
  - --dataset seadronessee: Real low-altitude UAV SeaDronesSee video sequences + 2D small-object GT
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from p2_block_detector import V0BaseClosedLoopDetector, decode_dense_predictions
from s4_observability_verifier import ObservabilityClosedLoopVerifier, box_iou_np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

WS_DET_CLASSES = ["pier", "buoy", "sailor", "ship", "boat", "vessel", "kayak"]
SDS_CLASSES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_rgb(img_rgb: np.ndarray) -> torch.Tensor:
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


def load_waterscenes_det_boxes(ann_path: str, orig_w: int, orig_h: int, tw: int, th: int):
    """Parse WaterScenes detection annotation (VOC XML or YOLO/CSV txt) -> (boxes [N,4], labels [N])."""
    boxes, labels = [], []
    if not os.path.isfile(ann_path):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    sx, sy = tw / float(orig_w), th / float(orig_h)
    if ann_path.endswith(".xml"):
        root = ET.parse(ann_path).getroot()
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            cls_id = WS_DET_CLASSES.index(name) if name in WS_DET_CLASSES else 0
            bb = obj.find("bndbox")
            if bb is None:
                continue
            x1 = float(bb.findtext("xmin")) * sx
            y1 = float(bb.findtext("ymin")) * sy
            x2 = float(bb.findtext("xmax")) * sx
            y2 = float(bb.findtext("ymax")) * sy
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(cls_id)
    else:
        with open(ann_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = re.split(r"[\s,]+", line.strip())
                if len(parts) < 5:
                    continue
                try:
                    c = int(float(parts[0]))
                    v1, v2, v3, v4 = map(float, parts[1:5])
                except ValueError:
                    continue
                # YOLO normalized cx,cy,w,h vs pixel x1,y1,x2,y2
                if max(v1, v2, v3, v4) <= 1.05:
                    cx, cy, bw, bh = v1 * tw, v2 * th, v3 * tw, v4 * th
                    x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
                else:
                    x1, y1, x2, y2 = v1 * sx, v2 * sy, v3 * sx, v4 * sy
                if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(max(0, min(c, len(WS_DET_CLASSES) - 1)))

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_yolo_boxes(txt_path: str, tw: int, th: int, num_classes: int):
    boxes, labels = [], []
    if not os.path.isfile(txt_path):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0.0, (cx - bw / 2.0) * tw)
            y1 = max(0.0, (cy - bh / 2.0) * th)
            x2 = min(float(tw), (cx + bw / 2.0) * tw)
            y2 = min(float(th), (cy + bh / 2.0) * th)
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(max(0, min(c, num_classes - 1)))
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_radar_points_and_map(csv_path: str, orig_w: int, orig_h: int, tw: int, th: int, radius: int = 4):
    """Return (radar5 [5, th, tw], radar_pts [N, 5] in resized pixel coords)."""
    rmap = np.zeros((5, th, tw), dtype=np.float32)
    if not csv_path or not os.path.isfile(csv_path):
        return rmap, np.zeros((0, 5), dtype=np.float32)
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return rmap, np.zeros((0, 5), dtype=np.float32)

    sx, sy = tw / float(orig_w), th / float(orig_h)
    u = np.clip(df["u"].values.astype(np.float32) * sx, 0, tw - 1)
    v = np.clip(df["v"].values.astype(np.float32) * sy, 0, th - 1)
    h_raw = df["comp_height"].values.astype(np.float32)
    vel_raw = df["comp_velocity"].values.astype(np.float32)
    pwr_raw = df["power"].values.astype(np.float32)

    pts = np.stack([u, v, h_raw, vel_raw, pwr_raw], axis=1)

    ch0 = np.clip((h_raw + 5.0) / 20.0, 0.0, 1.0)
    ch1 = np.clip((vel_raw + 10.0) / 20.0, 0.0, 1.0)
    ch2 = np.clip(pwr_raw / 40.0, 0.0, 1.0)
    row_conf = np.clip(0.35 + 0.65 * (v / float(max(th - 1, 1))), 0.2, 1.0)
    conf = np.clip(row_conf * (0.4 + 0.6 * ch2), 0.1, 1.0)
    for ui, vi, a, b, c, cf in zip(u.astype(np.int32), v.astype(np.int32), ch0, ch1, ch2, conf):
        pt = (int(ui), int(vi))
        cv2.circle(rmap[0], pt, radius, float(a), -1)
        cv2.circle(rmap[1], pt, radius, float(b), -1)
        cv2.circle(rmap[2], pt, radius, float(c), -1)
        cv2.circle(rmap[3], pt, radius, 1.0, -1)
        cv2.circle(rmap[4], pt, radius, float(cf), -1)
    return rmap, pts


def build_p2_targets(boxes: np.ndarray, labels: np.ndarray, H4: int, W4: int, num_classes: int, stride: int = 4):
    """Build anchor-free center-zone P2 targets: act_gt, obj_gt, reg_gt, cls_gt, pos_mask."""
    act_gt = np.zeros((1, H4, W4), dtype=np.float32)
    obj_gt = np.zeros((1, H4, W4), dtype=np.float32)
    reg_gt = np.zeros((4, H4, W4), dtype=np.float32)
    cls_gt = np.zeros((num_classes, H4, W4), dtype=np.float32)
    pos_mask = np.zeros((H4, W4), dtype=np.float32)

    if len(boxes) == 0:
        return act_gt, obj_gt, reg_gt, cls_gt, pos_mask

    # Sort largest -> smallest so tiny targets overwrite larger enclosing boxes
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    for idx in order:
        x1, y1, x2, y2 = boxes[idx] / float(stride)
        lbl = int(labels[idx])
        ix1 = max(0, int(math.floor(x1)))
        iy1 = max(0, int(math.floor(y1)))
        ix2 = min(W4 - 1, int(math.ceil(x2)))
        iy2 = min(H4 - 1, int(math.ceil(y2)))
        if ix2 < ix1 or iy2 < iy1:
            continue
        # Active mask covers entire GT box + 1 P2 cell margin
        ax1, ay1 = max(0, ix1 - 1), max(0, iy1 - 1)
        ax2, ay2 = min(W4 - 1, ix2 + 1), min(H4 - 1, iy2 + 1)
        act_gt[0, ay1 : ay2 + 1, ax1 : ax2 + 1] = 1.0

        # Positive detection center zone: inner 50% of box (min 1x1 cell around center)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        rx, ry = max(0.5, 0.28 * bw), max(0.5, 0.28 * bh)
        px1 = max(ix1, int(math.floor(cx - rx)))
        py1 = max(iy1, int(math.floor(cy - ry)))
        px2 = min(ix2, int(math.ceil(cx + rx)))
        py2 = min(iy2, int(math.ceil(cy + ry)))
        if px2 < px1:
            px1 = px2 = min(W4 - 1, max(0, int(round(cx))))
        if py2 < py1:
            py1 = py2 = min(H4 - 1, max(0, int(round(cy))))

        xs = np.arange(px1, px2 + 1, dtype=np.float32) + 0.5
        ys = np.arange(py1, py2 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        l = np.clip(gx - x1, 0.1, None)
        t = np.clip(gy - y1, 0.1, None)
        r = np.clip(x2 - gx, 0.1, None)
        b = np.clip(y2 - gy, 0.1, None)

        obj_gt[0, py1 : py2 + 1, px1 : px2 + 1] = 1.0
        pos_mask[py1 : py2 + 1, px1 : px2 + 1] = 1.0
        reg_gt[0, py1 : py2 + 1, px1 : px2 + 1] = l
        reg_gt[1, py1 : py2 + 1, px1 : px2 + 1] = t
        reg_gt[2, py1 : py2 + 1, px1 : px2 + 1] = r
        reg_gt[3, py1 : py2 + 1, px1 : px2 + 1] = b
        cls_gt[:, py1 : py2 + 1, px1 : px2 + 1] = 0.0
        cls_gt[lbl, py1 : py2 + 1, px1 : px2 + 1] = 1.0

    return act_gt, obj_gt, reg_gt, cls_gt, pos_mask


class SeqDetDataset(Dataset):
    """Unified sequential detection dataset for SeaDronesSee YOLO or WaterScenes RGB+4D Radar."""
    def __init__(self, records, img_size=(640, 512), num_classes=5, dataset_type="seadronessee", augment=False):
        self.records = records
        self.img_size = img_size  # (W, H)
        self.num_classes = num_classes
        self.dataset_type = dataset_type
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        tw, th = self.img_size
        raw = cv2.imread(rec["img"], cv2.IMREAD_COLOR)
        orig_h, orig_w = raw.shape[:2]
        img = cv2.cvtColor(cv2.resize(raw, (tw, th), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

        if self.dataset_type == "waterscenes":
            boxes, labels = load_waterscenes_det_boxes(rec["ann"], orig_w, orig_h, tw, th)
            radar5, radar_pts = load_radar_points_and_map(rec.get("radar", ""), orig_w, orig_h, tw, th)
        else:
            boxes, labels = load_yolo_boxes(rec["ann"], tw, th, self.num_classes)
            radar5 = np.zeros((5, th, tw), dtype=np.float32)
            radar_pts = np.zeros((0, 5), dtype=np.float32)

        if self.augment and random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            radar5 = np.ascontiguousarray(radar5[:, :, ::-1])
            if len(boxes) > 0:
                nx1 = tw - boxes[:, 2]
                nx2 = tw - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = nx1, nx2
            if len(radar_pts) > 0:
                radar_pts[:, 0] = (tw - 1) - radar_pts[:, 0]

        H4, W4 = th // 4, tw // 4
        act_gt, obj_gt, reg_gt, cls_gt, pos_mask = build_p2_targets(boxes, labels, H4, W4, self.num_classes, stride=4)

        return {
            "image": normalize_rgb(img),
            "radar5": torch.from_numpy(radar5),
            "act_gt": torch.from_numpy(act_gt),
            "obj_gt": torch.from_numpy(obj_gt),
            "reg_gt": torch.from_numpy(reg_gt),
            "cls_gt": torch.from_numpy(cls_gt),
            "pos_mask": torch.from_numpy(pos_mask),
            "boxes": boxes,
            "labels": labels,
            "radar_pts": radar_pts,
            "seq_id": rec["seq_id"],
            "stem": rec["stem"],
        }


def collate_det(batch):
    out = {}
    for k in ["image", "radar5", "act_gt", "obj_gt", "reg_gt", "cls_gt", "pos_mask"]:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    for k in ["boxes", "labels", "radar_pts", "seq_id", "stem"]:
        out[k] = [b[k] for b in batch]
    return out


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0):
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - pt) ** gamma) * bce
    num_pos = targets.sum().clamp_min(1.0)
    return loss.sum() / num_pos


def giou_ltrb_loss(pred_ltrb: torch.Tensor, gt_ltrb: torch.Tensor, pos_mask: torch.Tensor):
    pos = pos_mask > 0.5
    if not pos.any():
        return pred_ltrb.sum() * 0.0
    p = pred_ltrb.permute(0, 2, 3, 1)[pos]  # [N, 4]
    g = gt_ltrb.permute(0, 2, 3, 1)[pos]    # [N, 4]
    p_area = (p[:, 0] + p[:, 2]) * (p[:, 1] + p[:, 3])
    g_area = (g[:, 0] + g[:, 2]) * (g[:, 1] + g[:, 3])
    iw = torch.minimum(p[:, 0], g[:, 0]) + torch.minimum(p[:, 2], g[:, 2])
    ih = torch.minimum(p[:, 1], g[:, 1]) + torch.minimum(p[:, 3], g[:, 3])
    inter = iw.clamp_min(0.0) * ih.clamp_min(0.0)
    union = (p_area + g_area - inter).clamp_min(1e-6)
    iou = inter / union
    cw = torch.maximum(p[:, 0], g[:, 0]) + torch.maximum(p[:, 2], g[:, 2])
    ch = torch.maximum(p[:, 1], g[:, 1]) + torch.maximum(p[:, 3], g[:, 3])
    c_area = (cw * ch).clamp_min(1e-6)
    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).mean()


def compute_det_loss(out, batch):
    act_l = focal_bce_loss(out["act_logits"].float(), batch["act_gt"].float(), alpha=0.75, gamma=1.5)
    obj_l = focal_bce_loss(out["obj_logits"].float(), batch["obj_gt"].float(), alpha=0.25, gamma=2.0)
    cls_l = focal_bce_loss(out["cls_logits"].float(), batch["cls_gt"].float(), alpha=0.25, gamma=2.0)
    reg_l = giou_ltrb_loss(out["reg_pred"].float(), batch["reg_gt"].float(), batch["pos_mask"].float())
    return act_l + obj_l + cls_l + 2.0 * reg_l


def evaluate_predictions_on_sequence(gt_list, pred_list, small_area_px=1024.0, iou_thr=0.5):
    """
    Compute frame-by-frame TP/FP/FN, overall Recall/Precision/F1, Small-Target Recall,
    Weak-Echo (zero-radar) Recall, and per-GT hit array so we can measure exact
    Mode 2 misses vs Mode 3 feedback recoveries!
    """
    tp = fp = fn = 0
    sm_tp = sm_fn = 0
    wk_tp = wk_fn = 0
    gt_hit_flags = []  # aligned flat list of bools for exact Mode2->Mode3 recovery counting
    sm_flags = []
    wk_flags = []

    for gt, pr in zip(gt_list, pred_list):
        gboxes = gt["boxes"]
        rpts = gt.get("radar_pts", np.zeros((0, 5), dtype=np.float32))
        pboxes = pr["boxes"]
        pscores = pr["scores"]

        # Sort predictions by confidence descending
        if len(pscores) > 0:
            order = np.argsort(-pscores)
            pboxes = pboxes[order]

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

        for j, gb in enumerate(gboxes):
            area = max(0.0, gb[2] - gb[0]) * max(0.0, gb[3] - gb[1])
            is_sm = area <= small_area_px
            if rpts is not None and len(rpts) > 0:
                in_b = (rpts[:, 0] >= gb[0] - 6) & (rpts[:, 0] <= gb[2] + 6) & (rpts[:, 1] >= gb[1] - 6) & (rpts[:, 1] <= gb[3] + 6)
                is_wk = not bool(np.any(in_b))
            else:
                is_wk = is_sm  # vision-only UAV fallback: small targets are weak-echo proxy

            hit = bool(matched_gt[j])
            gt_hit_flags.append(hit)
            sm_flags.append(is_sm)
            wk_flags.append(is_wk)
            if not hit:
                fn += 1
            if is_sm:
                if hit:
                    sm_tp += 1
                else:
                    sm_fn += 1
            if is_wk:
                if hit:
                    wk_tp += 1
                else:
                    wk_fn += 1

    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    sm_rec = sm_tp / max(sm_tp + sm_fn, 1)
    wk_rec = wk_tp / max(wk_tp + wk_fn, 1)
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "gt_total": int(tp + fn),
        "recall": float(rec),
        "precision": float(prec),
        "f1": float(f1),
        "small_total": int(sm_tp + sm_fn),
        "small_recall": float(sm_rec),
        "weak_total": int(wk_tp + wk_fn),
        "weak_recall": float(wk_rec),
        "gt_hit_flags": np.array(gt_hit_flags, dtype=bool),
        "sm_flags": np.array(sm_flags, dtype=bool),
        "wk_flags": np.array(wk_flags, dtype=bool),
    }


def collect_records(dataset_type: str, data_root: str, max_train: int, max_val: int):
    """Collect sequential train & val records preserving video/timestamp frame ordering."""
    if dataset_type == "seadronessee":
        # Auto-discover train/val YOLO dirs
        def _load_split(sp):
            imgs = sorted(glob.glob(os.path.join(data_root, "**", "images", sp, "**", "*.jpg"), recursive=True))
            if not imgs:
                imgs = sorted(glob.glob(os.path.join(data_root, "**", sp, "images", "**", "*.jpg"), recursive=True))
            assert imgs, f"No {sp} images found under {data_root}"
            recs = []
            for p in imgs:
                stem = os.path.splitext(os.path.basename(p))[0]
                lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if not os.path.isfile(lp):
                    continue
                m = re.findall(r"\d+", stem)
                fid = int(m[-1]) if m else 0
                recs.append({"img": p, "ann": lp, "fid": fid, "stem": stem, "seq_id": "seq0"})
            recs.sort(key=lambda r: (r["fid"], r["stem"]))
            # Segment into genuine contiguous video clips (gap > 5 frame_ids starts a new clip)
            seq_idx = 0
            for i, r in enumerate(recs):
                if i > 0 and abs(r["fid"] - recs[i - 1]["fid"]) > 5:
                    seq_idx += 1
                r["seq_id"] = f"sds_{seq_idx:04d}"
            return recs

        tr = _load_split("train")
        va = _load_split("val")
        # For val, select longest contiguous video clips so temporal tracking & S4->S2 feedback are 100% real!
        from collections import defaultdict
        by_seq = defaultdict(list)
        for r in va:
            by_seq[r["seq_id"]].append(r)
        long_clips = sorted(by_seq.values(), key=lambda c: -len(c))
        va_seq = []
        for clip in long_clips:
            if max_val and len(va_seq) + len(clip) > max_val and len(va_seq) >= min(150, max_val):
                break
            va_seq.extend(clip)
        if max_val and len(va_seq) > max_val:
            va_seq = va_seq[:max_val]

        if max_train and len(tr) > max_train:
            step = max(1, len(tr) // max_train)
            tr = tr[::step][:max_train]
        return tr, va_seq, len(SDS_CLASSES)

    # WaterScenes sequential frames (timestamp sorted!)
    img_dir = os.path.join(data_root, "image")
    rad_dir = os.path.join(data_root, "radar")
    det_dirs = [
        os.path.join(data_root, "detection"),
        os.path.join(data_root, "detection", "Annotations"),
        os.path.join(data_root, "detection", "labels"),
    ]
    det_dir = next((d for d in det_dirs if os.path.isdir(d)), "")
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    all_recs = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        ap = ""
        if det_dir:
            for ext in [".xml", ".txt", ".csv"]:
                cand = os.path.join(det_dir, f"{stem}{ext}")
                if os.path.isfile(cand):
                    ap = cand
                    break
        rp = os.path.join(rad_dir, f"{stem}.csv")
        if ap:
            # Group timestamps separated by > 2.0s into distinct video clips
            try:
                ts = float(stem)
            except ValueError:
                ts = 0.0
            all_recs.append({"img": p, "ann": ap, "radar": rp, "ts": ts, "stem": stem, "seq_id": "ws0"})
    all_recs.sort(key=lambda r: (r["ts"], r["stem"]))
    seq_idx = 0
    for i, r in enumerate(all_recs):
        if i > 0 and abs(r["ts"] - all_recs[i - 1]["ts"]) > 3.0:
            seq_idx += 1
        r["seq_id"] = f"ws_{seq_idx:04d}"

    split_i = int(len(all_recs) * 0.8)
    tr, va = all_recs[:split_i], all_recs[split_i:]
    if max_train and len(tr) > max_train:
        tr = tr[:max_train]
    if max_val and len(va) > max_val:
        va = va[:max_val]
    return tr, va, len(WS_DET_CLASSES)


@torch.no_grad()
def run_3mode_benchmark(
    model,
    val_ds: SeqDetDataset,
    device: torch.device,
    use_radar: bool,
    act_thresh: float = 0.25,
    tile_size: int = 16,
    halo: int = 4,
    score_thresh: float = 0.30,
    wakeup_interval: int = 10,
):
    model.eval()
    tw, th = val_ds.img_size

    # 1. Mathematical equivalence check (Dense vs Block-Sparse with force_full=True)
    s0 = val_ds[0]
    x0 = s0["image"].unsqueeze(0).to(device)
    r0 = s0["radar5"].unsqueeze(0).to(device) if use_radar else torch.zeros_like(s0["radar5"].unsqueeze(0).to(device))
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        d_out = model(x0, r0)
        b_dense, sc_dense, _ = decode_dense_predictions(d_out, score_thresh=score_thresh)
        sp_full = model.forward_block_sparse(x0, r0, tile_size=tile_size, halo=halo, force_full=True, score_thresh=score_thresh)
    print(
        f"[Equivalence Check] Dense boxes={len(b_dense)} vs BlockSparse(force_full=True) boxes={len(sp_full['boxes'])}",
        flush=True,
    )

    # Preload val tensors to eliminate CPU disk I/O jitter from latency measurement!
    cached_val = []
    for i in range(len(val_ds)):
        item = val_ds[i]
        cached_val.append({
            "image": item["image"].unsqueeze(0).to(device),
            "radar5": (item["radar5"].unsqueeze(0).to(device) if use_radar else torch.zeros_like(item["radar5"].unsqueeze(0).to(device))),
            "boxes": item["boxes"],
            "labels": item["labels"],
            "radar_pts": item["radar_pts"] if use_radar else None,
            "seq_id": item["seq_id"],
            "stem": item["stem"],
        })

    # Warmup GPU
    for _ in range(20):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _ = model(cached_val[0]["image"], cached_val[0]["radar5"])
            _ = model.forward_block_sparse(cached_val[0]["image"], cached_val[0]["radar5"], act_thresh=act_thresh, tile_size=tile_size, halo=halo)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- MODE 1: Full-Frame Dense P2 ---
    m1_preds, m1_times, m1_s2_ms, m1_p2_ms = [], [], [], []
    dense_p2_gflops = model.estimate_p2_gflops(th // 4, tw // 4, n_active_tiles=None)
    for item in cached_val:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            f_fg, f_bg, _ = model.forward_s2(item["image"], item["radar5"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            obj, reg, cls = model.p2_head(f_fg, f_bg)
            bx, sc, lb = decode_dense_predictions({"obj_logits": obj, "reg_pred": reg, "cls_logits": cls}, score_thresh=score_thresh)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        m1_s2_ms.append((t1 - t0) * 1000.0)
        m1_p2_ms.append((t2 - t1) * 1000.0)
        m1_times.append((t2 - t0) * 1000.0)
        m1_preds.append({"boxes": bx.cpu().numpy(), "scores": sc.cpu().numpy(), "labels": lb.cpu().numpy()})

    # --- MODE 2: Block-Sparse P2, Feedback OFF ---
    m2_preds, m2_times, m2_ratios, m2_s2_ms, m2_p2_ms, m2_gflops = [], [], [], [], [], []
    for item in cached_val:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            sp = model.forward_block_sparse(
                item["image"], item["radar5"],
                act_thresh=act_thresh, tile_size=tile_size, halo=halo,
                feedback_tile_mask=None, force_full=False, score_thresh=score_thresh,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        m2_times.append((time.perf_counter() - t0) * 1000.0)
        m2_ratios.append(sp["active_tile_ratio"])
        m2_s2_ms.append(sp["s2_ms"])
        m2_p2_ms.append(sp["p2_ms"])
        m2_gflops.append(sp["p2_gflops"])
        m2_preds.append({
            "boxes": sp["boxes"].cpu().numpy(),
            "scores": sp["scores"].cpu().numpy(),
            "labels": sp["labels"].cpu().numpy(),
        })

    # --- MODE 3: Block-Sparse P2 + S4 Observability Feedback + Periodic Full-Frame Wakeup ---
    verifier = ObservabilityClosedLoopVerifier(
        img_w=tw, img_h=th, stride=4, tile_size=tile_size,
        vis_high=0.45, vis_med=score_thresh, wakeup_interval=wakeup_interval,
    )
    m3_preds, m3_times, m3_ratios, m3_s2_ms, m3_p2_ms, m3_s4_ms, m3_gflops = [], [], [], [], [], [], []
    m3_state_totals = {"state1_phys": 0, "state2_reject": 0, "state3_weak": 0, "state4_buf": 0}
    prev_seq = None
    for item in cached_val:
        if item["seq_id"] != prev_seq:
            verifier.reset()
            prev_seq = item["seq_id"]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fb_mask = verifier.get_feedback_tile_mask(device)
        do_wakeup = verifier.should_full_wakeup()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            sp = model.forward_block_sparse(
                item["image"], item["radar5"],
                act_thresh=act_thresh, tile_size=tile_size, halo=halo,
                feedback_tile_mask=fb_mask, force_full=do_wakeup, score_thresh=score_thresh,
            )
        t_s4_0 = time.perf_counter()
        bx_np = sp["boxes"].cpu().numpy()
        sc_np = sp["scores"].cpu().numpy()
        lb_np = sp["labels"].cpu().numpy()
        out_bx, out_sc, out_lb, cnts = verifier.step(bx_np, sc_np, lb_np, radar_pts=item["radar_pts"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        m3_times.append((t_end - t0) * 1000.0)
        m3_s2_ms.append(sp["s2_ms"])
        m3_p2_ms.append(sp["p2_ms"])
        m3_s4_ms.append((t_end - t_s4_0) * 1000.0)
        m3_gflops.append(sp["p2_gflops"])
        m3_ratios.append(sp["active_tile_ratio"])
        for k in m3_state_totals:
            m3_state_totals[k] += cnts[k]
        m3_preds.append({"boxes": out_bx, "scores": out_sc, "labels": out_lb})

    # Evaluate all 3 modes
    e1 = evaluate_predictions_on_sequence(cached_val, m1_preds)
    e2 = evaluate_predictions_on_sequence(cached_val, m2_preds)
    e3 = evaluate_predictions_on_sequence(cached_val, m3_preds)

    # Exact target-level miss & recovery accounting!
    m1_hits, m2_hits, m3_hits = e1["gt_hit_flags"], e2["gt_hit_flags"], e3["gt_hit_flags"]
    sm_f, wk_f = e1["sm_flags"], e1["wk_flags"]

    missed_by_m2 = m1_hits & (~m2_hits)
    recovered_by_m3 = missed_by_m2 & m3_hits
    sm_missed_m2 = missed_by_m2 & sm_f
    sm_recovered_m3 = recovered_by_m3 & sm_f
    wk_missed_m2 = missed_by_m2 & wk_f
    wk_recovered_m3 = recovered_by_m3 & wk_f

    def _lat_stats(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "fps": round(float(1000.0 / max(a.mean(), 1e-6)), 1),
        }

    l1, l2, l3 = _lat_stats(m1_times), _lat_stats(m2_times), _lat_stats(m3_times)
    report = {
        "n_val_frames": len(cached_val),
        "img_size": [tw, th],
        "tile_size": tile_size,
        "halo": halo,
        "act_thresh": act_thresh,
        "score_thresh": score_thresh,
        "wakeup_interval": wakeup_interval,
        "mode1_dense": {
            "recall": round(e1["recall"], 4), "precision": round(e1["precision"], 4), "f1": round(e1["f1"], 4),
            "small_recall": round(e1["small_recall"], 4), "weak_recall": round(e1["weak_recall"], 4),
            "active_tile_pct": 100.0,
            "s2_mean_ms": round(float(np.mean(m1_s2_ms)), 2),
            "p2_mean_ms": round(float(np.mean(m1_p2_ms)), 2),
            "p2_gflops": round(dense_p2_gflops, 3),
            "latency": l1,
        },
        "mode2_sparse_nofb": {
            "recall": round(e2["recall"], 4), "precision": round(e2["precision"], 4), "f1": round(e2["f1"], 4),
            "small_recall": round(e2["small_recall"], 4), "weak_recall": round(e2["weak_recall"], 4),
            "active_tile_pct": round(float(np.mean(m2_ratios) * 100.0), 2),
            "s2_mean_ms": round(float(np.mean(m2_s2_ms)), 2),
            "p2_mean_ms": round(float(np.mean(m2_p2_ms)), 2),
            "p2_gflops": round(float(np.mean(m2_gflops)), 3),
            "p2_gflops_saved_pct": round((1.0 - float(np.mean(m2_gflops)) / max(dense_p2_gflops, 1e-6)) * 100.0, 2),
            "p2_speedup": round(float(np.mean(m1_p2_ms)) / max(float(np.mean(m2_p2_ms)), 1e-6), 2),
            "latency": l2,
            "speedup_vs_dense": round(l1["mean_ms"] / max(l2["mean_ms"], 1e-6), 3),
            "ms_saved_vs_dense": round(l1["mean_ms"] - l2["mean_ms"], 2),
        },
        "mode3_sparse_closedloop": {
            "recall": round(e3["recall"], 4), "precision": round(e3["precision"], 4), "f1": round(e3["f1"], 4),
            "small_recall": round(e3["small_recall"], 4), "weak_recall": round(e3["weak_recall"], 4),
            "active_tile_pct": round(float(np.mean(m3_ratios) * 100.0), 2),
            "s2_mean_ms": round(float(np.mean(m3_s2_ms)), 2),
            "p2_mean_ms": round(float(np.mean(m3_p2_ms)), 2),
            "s4_mean_ms": round(float(np.mean(m3_s4_ms)), 2),
            "p2_gflops": round(float(np.mean(m3_gflops)), 3),
            "p2_gflops_saved_pct": round((1.0 - float(np.mean(m3_gflops)) / max(dense_p2_gflops, 1e-6)) * 100.0, 2),
            "p2_speedup": round(float(np.mean(m1_p2_ms)) / max(float(np.mean(m3_p2_ms)), 1e-6), 2),
            "latency": l3,
            "speedup_vs_dense": round(l1["mean_ms"] / max(l3["mean_ms"], 1e-6), 3),
            "ms_saved_vs_dense": round(l1["mean_ms"] - l3["mean_ms"], 2),
            "extra_ms_over_m2": round(l3["mean_ms"] - l2["mean_ms"], 2),
            "s4_state_counts": m3_state_totals,
        },
        "miss_and_recovery_accounting": {
            "gt_total": e1["gt_total"],
            "m1_detected": int(m1_hits.sum()),
            "missed_by_m2_vs_m1": int(missed_by_m2.sum()),
            "recovered_by_m3": int(recovered_by_m3.sum()),
            "recovery_rate_pct": round(float(recovered_by_m3.sum() / max(missed_by_m2.sum(), 1) * 100.0), 2),
            "small_missed_by_m2": int(sm_missed_m2.sum()),
            "small_recovered_by_m3": int(sm_recovered_m3.sum()),
            "weak_missed_by_m2": int(wk_missed_m2.sum()),
            "weak_recovered_by_m3": int(wk_recovered_m3.sum()),
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["seadronessee", "waterscenes"], required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", default=SCRIPT_DIR)
    parser.add_argument("--img-w", type=int, default=1024)
    parser.add_argument("--img-h", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-train", type=int, default=1600)
    parser.add_argument("--max-val", type=int, default=250)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--halo", type=int, default=4)
    parser.add_argument("--act-thresh", type=float, default=0.30)
    parser.add_argument("--score-thresh", type=float, default=0.30)
    parser.add_argument("--wakeup-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.out_dir, "weights"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "results"), exist_ok=True)

    tr_recs, va_recs, num_classes = collect_records(args.dataset, args.data_root, args.max_train, args.max_val)
    use_radar = (args.dataset == "waterscenes")
    print(f"=== [Exp1 {args.dataset}] train={len(tr_recs)} | val={len(va_recs)} | classes={num_classes} | size={args.img_w}x{args.img_h} | radar={use_radar} ===", flush=True)

    train_ds = SeqDetDataset(tr_recs, img_size=(args.img_w, args.img_h), num_classes=num_classes, dataset_type=args.dataset, augment=True)
    val_ds = SeqDetDataset(va_recs, img_size=(args.img_w, args.img_h), num_classes=num_classes, dataset_type=args.dataset, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_det, drop_last=True)

    model = V0BaseClosedLoopDetector(num_classes=num_classes, dim=64, head_dim=128, head_convs=4, use_radar_gate=use_radar, pretrained=True).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Exp1] V0BaseClosedLoopDetector params={params_m:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    wpath = os.path.join(args.out_dir, "weights", f"exp1_v0base_{args.dataset}.pth")
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_l, steps = 0.0, 0
        for batch in tqdm(train_loader, desc=f"[Exp1 {args.dataset}] Ep {ep}/{args.epochs}", leave=False):
            img = batch["image"].to(device, non_blocking=True)
            rad = batch["radar5"].to(device, non_blocking=True) if use_radar else torch.zeros_like(batch["radar5"].to(device, non_blocking=True))
            bt = {k: batch[k].to(device, non_blocking=True) for k in ["act_gt", "obj_gt", "reg_gt", "cls_gt", "pos_mask"]}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(img, rad)
                loss = compute_det_loss(out, bt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tot_l += float(loss.item())
            steps += 1
        sched.step()
        print(f"[Exp1 {args.dataset}] Ep {ep:02d}/{args.epochs:02d} | train_loss={tot_l/max(steps,1):.4f}", flush=True)

    torch.save({"model": model.state_dict(), "args": vars(args)}, wpath)

    # Sweep 2 operating thresholds (balanced 0.30 & aggressive 0.45) to show clear speed/recall trade-off!
    all_reports = {}
    for athr in [0.25, 0.40]:
        rep = run_3mode_benchmark(
            model, val_ds, device, use_radar=use_radar,
            act_thresh=athr, tile_size=args.tile_size, halo=args.halo,
            score_thresh=args.score_thresh, wakeup_interval=args.wakeup_interval,
        )
        all_reports[f"act_thr_{athr:.2f}"] = rep
        m1, m2, m3 = rep["mode1_dense"], rep["mode2_sparse_nofb"], rep["mode3_sparse_closedloop"]
        acc = rep["miss_and_recovery_accounting"]
        print(
            f"\n=== BENCHMARK [{args.dataset} | act_thr={athr:.2f}] ===\n"
            f"  Mode1 Dense      : Rec={m1['recall']:.4f} SmRec={m1['small_recall']:.4f} Prec={m1['precision']:.4f} | P2={m1['p2_mean_ms']}ms ({m1['p2_gflops']}G) | E2E Mean={m1['latency']['mean_ms']}ms P95={m1['latency']['p95_ms']}ms\n"
            f"  Mode2 SparseNoFB : Rec={m2['recall']:.4f} SmRec={m2['small_recall']:.4f} Prec={m2['precision']:.4f} | Tiles={m2['active_tile_pct']}% | P2={m2['p2_mean_ms']}ms ({m2['p2_speedup']}x, -{m2['p2_gflops_saved_pct']}% GFLOPs) | E2E Mean={m2['latency']['mean_ms']}ms P95={m2['latency']['p95_ms']}ms ({m2['speedup_vs_dense']}x)\n"
            f"  Mode3 ClosedLoop : Rec={m3['recall']:.4f} SmRec={m3['small_recall']:.4f} Prec={m3['precision']:.4f} | Tiles={m3['active_tile_pct']}% | P2={m3['p2_mean_ms']}ms ({m3['p2_speedup']}x, -{m3['p2_gflops_saved_pct']}% GFLOPs) S4={m3['s4_mean_ms']}ms | E2E Mean={m3['latency']['mean_ms']}ms P95={m3['latency']['p95_ms']}ms ({m3['speedup_vs_dense']}x, +{m3['extra_ms_over_m2']}ms)\n"
            f"  Miss & Recovery  : M1_hit={acc['m1_detected']}/{acc['gt_total']} | Missed_by_M2={acc['missed_by_m2_vs_m1']} | Recovered_by_M3={acc['recovered_by_m3']} ({acc['recovery_rate_pct']}%) | SmallMissed={acc['small_missed_by_m2']} -> SmallRecov={acc['small_recovered_by_m3']}",
            flush=True,
        )

    out_json = os.path.join(args.out_dir, "results", f"exp1_closedloop_{args.dataset}_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False)
    print(f"Saved report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
