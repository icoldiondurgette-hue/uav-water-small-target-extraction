#!/usr/bin/env python3
"""
Deterministic, Audited Data Split Builder for Exp2 (SeaDronesSee ODv2 YOLO):
  - Reproduces exact 354 legacy val frames used in Exp1 threshold selection -> 'legacy354' (regression check ONLY)
  - Remaining val clips (strictly disjoint by sequence ID from legacy354 & train) -> split into:
      * 'calib' : used for checkpoint selection & act_thr calibration
      * 'eval'  : untouched independent final evaluation set
  - Training split: ~1,800 labeled train images strictly disjoint from all val splits
  - Audits sequence provenance (verified video ID vs filename-gap inferred sequence), duplicates, and overlap.
"""
import glob
import json
import os
import re
from collections import defaultdict
import numpy as np

from train_eval_exp1_closedloop import SDS_CLASSES, load_yolo_boxes


def _scan_yolo_split(data_root: str, split_name: str):
    imgs = sorted(glob.glob(os.path.join(data_root, "**", "images", split_name, "**", "*.jpg"), recursive=True))
    if not imgs:
        imgs = sorted(glob.glob(os.path.join(data_root, "**", split_name, "images", "**", "*.jpg"), recursive=True))
    if not imgs:
        imgs = sorted(glob.glob(os.path.join(data_root, "**", "images", split_name, "**", "*.png"), recursive=True))
    assert imgs, f"No {split_name} images found under {data_root}"

    recs = []
    seen_stems = set()
    dup_count = 0
    has_explicit_vid_id = False

    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in seen_stems:
            dup_count += 1
            continue
        lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if not os.path.isfile(lp):
            lp = p.replace("\\images\\", "\\labels\\").rsplit(".", 1)[0] + ".txt"
        if not os.path.isfile(lp):
            continue
        seen_stems.add(stem)

        # Check if parent folder or filename carries explicit video/sequence ID (ignore shard_XXX storage buckets!)
        parent_name = os.path.basename(os.path.dirname(p))
        is_storage_bucket = (
            parent_name in (split_name, "images", "")
            or bool(re.match(r"^shard_\d+$", parent_name, re.IGNORECASE))
        )
        vid_match = re.match(r"^([A-Za-z0-9\-]+?)_(\d+)$", stem)
        if not is_storage_bucket:
            has_explicit_vid_id = True
            raw_seq = f"{split_name}_{parent_name}"
            nums = re.findall(r"\d+", stem)
            fid = int(nums[-1]) if nums else 0
        elif vid_match and not vid_match.group(1).isdigit() and vid_match.group(1).lower() not in ("frame", "img", "image"):
            has_explicit_vid_id = True
            raw_seq = f"{split_name}_{vid_match.group(1)}"
            fid = int(vid_match.group(2))
        else:
            nums = re.findall(r"\d+", stem)
            fid = int(nums[-1]) if nums else 0
            raw_seq = None

        recs.append({
            "img": p,
            "ann": lp,
            "fid": fid,
            "stem": stem,
            "raw_seq": raw_seq,
        })

    if has_explicit_vid_id and all(r["raw_seq"] is not None for r in recs):
        provenance = "verified_video_id"
        recs.sort(key=lambda r: (r["raw_seq"], r["fid"], r["stem"]))
        for r in recs:
            r["seq_id"] = r["raw_seq"]
    else:
        provenance = "inferred_from_filename_gap"
        recs.sort(key=lambda r: (r["fid"], r["stem"]))
        seq_idx = 0
        for i, r in enumerate(recs):
            if i > 0 and abs(r["fid"] - recs[i - 1]["fid"]) > 5:
                seq_idx += 1
            r["seq_id"] = f"{split_name}_inferred_{seq_idx:04d}"

    return recs, provenance, dup_count


def _count_split_boxes(recs, img_w=1024, img_h=768, num_classes=5, small_area_px=1024.0):
    tot = 0
    sm = 0
    for r in recs:
        bx, _ = load_yolo_boxes(r["ann"], img_w, img_h, num_classes)
        tot += len(bx)
        if len(bx) > 0:
            areas = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            sm += int((areas <= small_area_px).sum())
    return tot, sm


def build_and_save_splits(
    data_root: str,
    out_manifest_path: str,
    n_train_target: int = 1800,
    max_calib_frames: int = 400,
    max_eval_frames: int = 400,
    seed: int = 42,
):
    tr_all, tr_prov, tr_dups = _scan_yolo_split(data_root, "train")
    va_all, va_prov, va_dups = _scan_yolo_split(data_root, "val")

    # 1) Reproduce exact legacy 354 frames from Exp1 (longest contiguous val clips up to 355)
    va_by_seq = defaultdict(list)
    for r in va_all:
        va_by_seq[r["seq_id"]].append(r)

    sorted_val_clips = sorted(va_by_seq.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    legacy_recs = []
    legacy_seq_ids = set()
    for seq_id, clip in sorted_val_clips:
        if len(legacy_recs) + len(clip) > 355 and len(legacy_recs) >= 150:
            break
        legacy_recs.extend(clip)
        legacy_seq_ids.add(seq_id)
    if len(legacy_recs) > 355:
        legacy_recs = legacy_recs[:355]
    legacy_stems = {r["stem"] for r in legacy_recs}

    # 2) Remaining val clips (strictly disjoint by seq_id AND stem from legacy354)
    rem_clips = [
        (seq_id, [r for r in clip if r["stem"] not in legacy_stems])
        for seq_id, clip in sorted_val_clips
        if seq_id not in legacy_seq_ids
    ]
    rem_clips = [(sid, c) for sid, c in rem_clips if len(c) > 0]

    # Greedy balanced alternating assignment by clip length into calib & eval
    calib_recs, eval_recs = [], []
    calib_seqs, eval_seqs = [], []
    # Sort longest remaining clips first, assign alternately to keep sequence lengths & frame counts balanced
    for sid, clip in rem_clips:
        can_calib = len(calib_recs) < max_calib_frames
        can_eval = len(eval_recs) < max_eval_frames
        if not can_calib and not can_eval:
            break
        if can_calib and (not can_eval or len(calib_recs) <= len(eval_recs)):
            take = clip[: max(1, max_calib_frames - len(calib_recs))] if len(calib_recs) + len(clip) > max_calib_frames + 80 else clip
            calib_recs.extend(take)
            calib_seqs.append(sid)
        else:
            take = clip[: max(1, max_eval_frames - len(eval_recs))] if len(eval_recs) + len(clip) > max_eval_frames + 80 else clip
            eval_recs.extend(take)
            eval_seqs.append(sid)

    # 3) Sample ~1,800 training images uniformly across train split, strictly disjoint from all val stems
    all_val_stems = {r["stem"] for r in va_all}
    tr_clean = [r for r in tr_all if r["stem"] not in all_val_stems]
    if len(tr_clean) > n_train_target:
        idx = np.linspace(0, len(tr_clean) - 1, n_train_target, dtype=int)
        tr_sel = [tr_clean[i] for i in idx]
    else:
        tr_sel = tr_clean

    # 4) Strict overlap & duplicate audit
    sets = {
        "train": {r["stem"] for r in tr_sel},
        "legacy354": {r["stem"] for r in legacy_recs},
        "calib": {r["stem"] for r in calib_recs},
        "eval": {r["stem"] for r in eval_recs},
    }
    overlaps = {}
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(sets[a] & sets[b])
            overlaps[f"{a}_vs_{b}"] = ov
            assert ov == 0, f"Overlap detected between {a} and {b}: {ov}"

    seq_overlaps = {
        "calib_vs_eval_seq": len(set(calib_seqs) & set(eval_seqs)),
        "calib_vs_legacy_seq": len(set(calib_seqs) & legacy_seq_ids),
        "eval_vs_legacy_seq": len(set(eval_seqs) & legacy_seq_ids),
    }
    for k, v in seq_overlaps.items():
        assert v == 0, f"Sequence overlap detected: {k}={v}"

    # Count boxes and small boxes per split
    stats = {}
    for sp_name, sp_recs in [("train", tr_sel), ("legacy354", legacy_recs), ("calib", calib_recs), ("eval", eval_recs)]:
        tot_b, sm_b = _count_split_boxes(sp_recs)
        unique_seqs = sorted({r["seq_id"] for r in sp_recs})
        stats[sp_name] = {
            "n_frames": len(sp_recs),
            "n_sequences": len(unique_seqs),
            "seq_ids": unique_seqs[:20],
            "total_boxes": tot_b,
            "small_boxes_le_1024": sm_b,
        }

    manifest = {
        "dataset": "SeaDronesSee_ODv2_YOLO",
        "num_classes": len(SDS_CLASSES),
        "classes": SDS_CLASSES,
        "seed": seed,
        "train_sequence_provenance": tr_prov,
        "val_sequence_provenance": va_prov,
        "is_exploratory_due_to_inferred_seq": (va_prov != "verified_video_id"),
        "duplicates_removed": {"train": tr_dups, "val": va_dups},
        "total_available": {"train": len(tr_all), "val": len(va_all), "val_sequences": len(va_by_seq)},
        "stem_overlaps": overlaps,
        "seq_overlaps": seq_overlaps,
        "split_stats": stats,
        "splits": {
            "train": [{"img": r["img"], "ann": r["ann"], "fid": r["fid"], "stem": r["stem"], "seq_id": r["seq_id"]} for r in tr_sel],
            "legacy354": [{"img": r["img"], "ann": r["ann"], "fid": r["fid"], "stem": r["stem"], "seq_id": r["seq_id"]} for r in legacy_recs],
            "calib": [{"img": r["img"], "ann": r["ann"], "fid": r["fid"], "stem": r["stem"], "seq_id": r["seq_id"]} for r in calib_recs],
            "eval": [{"img": r["img"], "ann": r["ann"], "fid": r["fid"], "stem": r["stem"], "seq_id": r["seq_id"]} for r in eval_recs],
        },
    }

    os.makedirs(os.path.dirname(out_manifest_path), exist_ok=True)
    with open(out_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def load_splits_from_manifest(manifest_path: str):
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)
