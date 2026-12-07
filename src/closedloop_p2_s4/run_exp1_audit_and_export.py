#!/usr/bin/env python3
"""
Exp1 Follow-up Audit & Deployment Package Builder:
  1. Trajectory-level GT audit (persistent track_id + track_age + cold-start vs re-acquired)
     to verify exact origin of the extra boxes recovered by D_Both over B_PosFB_Only at act_thr=0.92.
  2. Sweep periodic wakeup N in {10, 20, 30} at act_thr in {0.90, 0.92} (+ 0.60+A and Dense+S4).
  3. Export deployment-ready SINGLE-FILE (inlined weights, no .onnx.data sidecar) ONNX models:
     - v0base_full_dense_1024x768.onnx  (static [1,3,768,1024])
     - v0base_s2_1024x768.onnx          (static [1,3,768,1024])
     - v0base_p2_block_dynK_40x40.onnx  (DYNAMIC batch K in [1..48], [K,64,40,40])
  4. Scan Google Drive datasets_raw for contiguous RGB+4D Radar sequences.
"""
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn as nn

DST = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop"
sys.path.insert(0, DST)

from p2_block_detector import V0BaseClosedLoopDetector, decode_dense_predictions
from s4_observability_verifier import ObservabilityClosedLoopVerifier
from train_eval_exp1_closedloop import (
    SDS_CLASSES,
    SeqDetDataset,
    evaluate_predictions_on_sequence,
)


def collect_seadronessee_val_only(data_root: str, max_val: int = 355):
    imgs = sorted(glob.glob(os.path.join(data_root, "**", "images", "val", "**", "*.jpg"), recursive=True))
    if not imgs:
        imgs = sorted(glob.glob(os.path.join(data_root, "**", "val", "images", "**", "*.jpg"), recursive=True))
    assert imgs, f"No val images found under {data_root}"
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
    seq_idx = 0
    for i, r in enumerate(recs):
        if i > 0 and abs(r["fid"] - recs[i - 1]["fid"]) > 5:
            seq_idx += 1
        r["seq_id"] = f"sds_{seq_idx:04d}"
    by_seq = defaultdict(list)
    for r in recs:
        by_seq[r["seq_id"]].append(r)
    long_clips = sorted(by_seq.values(), key=lambda c: -len(c))
    va_seq = []
    for clip in long_clips:
        if max_val and len(va_seq) + len(clip) > max_val and len(va_seq) >= min(150, max_val):
            break
        va_seq.extend(clip)
    if max_val and len(va_seq) > max_val:
        va_seq = va_seq[:max_val]
    return va_seq, len(SDS_CLASSES)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


def build_gt_trajectories(cached_val, iou_thr=0.25, center_dist_thr=45.0, max_gap=3):
    """
    Link consecutive GT boxes within each video clip into persistent trajectories (gt_track_id).
    Returns a flat metadata list aligned 1:1 with gt_hit_flags from evaluate_predictions_on_sequence.
    """
    meta_flat = []
    next_tid = 0
    active_tracks = {}  # tid -> {"box": [4], "last_f": int, "first_f": int, "appearances": int}
    prev_seq = None
    seq_f = 0

    for g_idx, item in enumerate(cached_val):
        if item["seq_id"] != prev_seq:
            active_tracks = {}
            prev_seq = item["seq_id"]
            seq_f = 0
        else:
            seq_f += 1

        # Expire stale tracks
        active_tracks = {tid: st for tid, st in active_tracks.items() if (seq_f - st["last_f"]) <= max_gap}
        gboxes = item["boxes"]
        tids = list(active_tracks.keys())
        matched_gt = {}

        if len(gboxes) > 0 and len(tids) > 0:
            tboxes = np.array([active_tracks[t]["box"] for t in tids], dtype=np.float32)
            iou_m = box_iou_matrix(gboxes, tboxes)
            gc = 0.5 * (gboxes[:, :2] + gboxes[:, 2:])
            tc = 0.5 * (tboxes[:, :2] + tboxes[:, 2:])
            dist_m = np.linalg.norm(gc[:, None, :] - tc[None, :, :], axis=-1)

            # Combined score: prefer IoU >= iou_thr, fallback to close center distance for tiny fast targets
            cand = []
            for gi in range(len(gboxes)):
                for ti in range(len(tids)):
                    if iou_m[gi, ti] >= iou_thr or dist_m[gi, ti] <= center_dist_thr:
                        score = iou_m[gi, ti] + max(0.0, 1.0 - dist_m[gi, ti] / center_dist_thr) * 0.25
                        cand.append((score, gi, ti))
            cand.sort(reverse=True)
            used_g, used_t = set(), set()
            for _, gi, ti in cand:
                if gi in used_g or ti in used_t:
                    continue
                used_g.add(gi)
                used_t.add(ti)
                matched_gt[gi] = tids[ti]

        for gi in range(len(gboxes)):
            box = gboxes[gi]
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            is_small = area < 1024.0
            if gi in matched_gt:
                tid = matched_gt[gi]
                st = active_tracks[tid]
                st["box"] = box.copy()
                st["last_f"] = seq_f
                st["appearances"] += 1
                age = seq_f - st["first_f"]
                app_idx = st["appearances"]
            else:
                tid = next_tid
                next_tid += 1
                active_tracks[tid] = {"box": box.copy(), "last_f": seq_f, "first_f": seq_f, "appearances": 1}
                age = 0
                app_idx = 1

            meta_flat.append({
                "global_frame": g_idx,
                "seq_id": item["seq_id"],
                "seq_frame": seq_f,
                "stem": item["stem"],
                "gt_idx_in_frame": gi,
                "gt_track_id": tid,
                "track_age_frames": age,
                "track_appearance_num": app_idx,
                "area_px2": round(area, 1),
                "is_small": is_small,
                "box": [round(float(v), 1) for v in box.tolist()],
            })
    return meta_flat


@torch.no_grad()
def eval_cfg(model, cached_val, device, tw, th, act_thresh, use_pos_fb, wakeup_interval, force_dense=False):
    verifier = ObservabilityClosedLoopVerifier(
        img_w=tw, img_h=th, stride=4, tile_size=32,
        vis_high=0.45, vis_med=0.30, wakeup_interval=wakeup_interval,
    )
    dense_gflops = model.estimate_p2_gflops(th // 4, tw // 4, n_active_tiles=None)
    preds, ratios, gflops_list, k_list = [], [], [], []
    prev_seq = None
    for item in cached_val:
        if item["seq_id"] != prev_seq:
            verifier.reset()
            prev_seq = item["seq_id"]
        if force_dense:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                f_fg, f_bg, _ = model.forward_s2(item["image"], item["radar5"])
                obj, reg, cls = model.p2_head(f_fg, f_bg)
                bx, sc, lb = decode_dense_predictions({"obj_logits": obj, "reg_pred": reg, "cls_logits": cls}, score_thresh=0.30)
            ratio, gf, k = 1.0, dense_gflops, 48
        else:
            fb_mask = verifier.get_feedback_tile_mask(device) if use_pos_fb else None
            do_wakeup = verifier.should_full_wakeup() if wakeup_interval > 0 else False
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sp = model.forward_block_sparse(
                    item["image"], item["radar5"],
                    act_thresh=act_thresh, tile_size=32, halo=4,
                    feedback_tile_mask=fb_mask, force_full=do_wakeup, score_thresh=0.30,
                )
            bx, sc, lb = sp["boxes"], sp["scores"], sp["labels"]
            ratio, gf, k = sp["active_tile_ratio"], sp["p2_gflops"], sp["n_active_tiles"]
        out_bx, out_sc, out_lb, _ = verifier.step(bx.cpu().numpy(), sc.cpu().numpy(), lb.cpu().numpy(), radar_pts=None)
        ratios.append(ratio)
        gflops_list.append(gf)
        k_list.append(k)
        preds.append({"boxes": out_bx, "scores": out_sc, "labels": out_lb})

    ev = evaluate_predictions_on_sequence(cached_val, preds)
    mean_gf = float(np.mean(gflops_list))
    return {
        "recall": round(ev["recall"], 4),
        "small_recall": round(ev["small_recall"], 4),
        "precision": round(ev["precision"], 4),
        "f1": round(ev["f1"], 4),
        "active_tile_pct": round(float(np.mean(ratios) * 100.0), 2),
        "k_mean": round(float(np.mean(k_list)), 2),
        "k_p95": int(np.percentile(k_list, 95)),
        "k_max": int(np.max(k_list)),
        "p2_gflops_saved_pct": round((1.0 - mean_gf / max(dense_gflops, 1e-6)) * 100.0, 2),
        "gt_hit_flags": ev["gt_hit_flags"],
        "sm_flags": ev["sm_flags"],
    }


def export_standalone_onnx(model, device, out_dir):
    """Export SINGLE-FILE inlined ONNX models including DYNAMIC-BATCH P2 Block Head (K in [1..48])."""
    model.eval()
    deploy_dir = os.path.join(out_dir, "deploy_onnx")
    os.makedirs(deploy_dir, exist_ok=True)

    class _S2Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            f_fg, f_bg, act = self.m.forward_s2(x, None)
            return f_fg, f_bg, torch.sigmoid(act)

    class _FullDenseWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            o = self.m(x, None)
            return o["act_logits"], o["obj_logits"], o["reg_pred"], o["cls_logits"]

    class _P2BlockDynKWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.p2 = m.p2_head
        def forward(self, fg_blk, bg_blk):
            return self.p2(fg_blk, bg_blk)

    def _export_single_file(wrap, inp, out_path, in_names, out_names, dynamic_shapes=None, dynamic_axes=None):
        tmp_path = out_path + ".tmp.onnx"
        # Try legacy TorchScript exporter first for clean single-file dynamic batch (no dynamo external-data issues), fallback to opset 18
        try:
            kwargs = dict(
                input_names=in_names,
                output_names=out_names,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
            if dynamic_axes is not None:
                kwargs["dynamic_axes"] = dynamic_axes
            torch.onnx.export(wrap, inp, tmp_path, **kwargs)
        except Exception as e1:
            print(f"  [ONNX] legacy export fallback ({e1}), using dynamo exporter...", flush=True)
            kwargs = dict(
                input_names=in_names,
                output_names=out_names,
                opset_version=18,
            )
            if dynamic_shapes is not None:
                kwargs["dynamic_shapes"] = dynamic_shapes
            torch.onnx.export(wrap, inp, tmp_path, **kwargs)

        # Inline any external data into a single self-contained .onnx file
        m_onnx = onnx.load(tmp_path, load_external_data=True)
        onnx.save_model(m_onnx, out_path, save_as_external_data=False)
        for ext in ["", ".data"]:
            if os.path.exists(tmp_path + ext):
                os.remove(tmp_path + ext)
        # Verify model structure & check no external data references remain
        onnx.checker.check_model(out_path)
        sz_mb = os.path.getsize(out_path) / 1e6
        print(f"[ONNX] Exported standalone single-file: {os.path.basename(out_path)} ({sz_mb:.2f} MB)", flush=True)
        return {"path": out_path, "size_mb": round(sz_mb, 2)}

    x_1024 = torch.randn(1, 3, 768, 1024, device=device)
    fg_blk = torch.randn(8, 64, 40, 40, device=device)
    bg_blk = torch.randn(8, 64, 40, 40, device=device)

    results = {}
    results["v0base_s2_1024x768.onnx"] = _export_single_file(
        _S2Wrap(model), (x_1024,),
        os.path.join(deploy_dir, "v0base_s2_1024x768.onnx"),
        ["image"], ["F_fg", "F_bg", "act_prob"],
    )
    results["v0base_full_dense_1024x768.onnx"] = _export_single_file(
        _FullDenseWrap(model), (x_1024,),
        os.path.join(deploy_dir, "v0base_full_dense_1024x768.onnx"),
        ["image"], ["act_logits", "obj_logits", "reg_pred", "cls_logits"],
    )
    dyn_k = torch.export.Dim("K", min=1, max=48)
    results["v0base_p2_block_dynK_40x40.onnx"] = _export_single_file(
        _P2BlockDynKWrap(model), (fg_blk, bg_blk),
        os.path.join(deploy_dir, "v0base_p2_block_dynK_40x40.onnx"),
        ["fg_blocks", "bg_blocks"], ["obj_logits", "reg_pred", "cls_logits"],
        dynamic_shapes={"fg_blk": {0: dyn_k}, "bg_blk": {0: dyn_k}},
        dynamic_axes={
            "fg_blocks": {0: "K"}, "bg_blocks": {0: "K"},
            "obj_logits": {0: "K"}, "reg_pred": {0: "K"}, "cls_logits": {0: "K"},
        },
    )
    # Inspect dynamic dim of exported P2 ONNX
    m_p2 = onnx.load(results["v0base_p2_block_dynK_40x40.onnx"]["path"])
    inp0 = m_p2.graph.input[0].type.tensor_type.shape.dim
    out0 = m_p2.graph.output[0].type.tensor_type.shape.dim
    results["p2_dynK_io_shapes"] = {
        "input_fg_blocks": [d.dim_param or d.dim_value for d in inp0],
        "output_obj_logits": [d.dim_param or d.dim_value for d in out0],
    }
    print(f"[ONNX] P2 DynK verified I/O: {results['p2_dynK_io_shapes']}", flush=True)
    return results


def scan_drive_multimodal():
    root = "/content/drive/MyDrive/seg_benchmark/datasets_raw"
    out = {}
    if not os.path.isdir(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        if rel.count(os.sep) <= 2:
            out[rel] = {
                "subdirs": sorted(dirnames)[:12],
                "files": [(f, round(os.path.getsize(os.path.join(dirpath, f)) / 1e6, 1)) for f in sorted(filenames)[:15]],
            }
    return out


def main():
    device = torch.device("cuda")
    print(f"=== Exp1 Audit + N=20/30 Sweep + Standalone DynK ONNX on {torch.cuda.get_device_name(0)} ===", flush=True)

    va, nc = collect_seadronessee_val_only("/content/data/seadronessee", max_val=355)
    val_ds = SeqDetDataset(va, img_size=(1024, 768), num_classes=nc, dataset_type="seadronessee", augment=False)
    tw, th = val_ds.img_size

    model = V0BaseClosedLoopDetector(
        num_classes=nc, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
    ).to(device)
    model.load_state_dict(torch.load(f"{DST}/weights/exp1_v0base_seadronessee_fixed.pth", map_location=device, weights_only=False)["model"])
    model.eval()

    cached_val = []
    for i in range(len(val_ds)):
        it = val_ds[i]
        cached_val.append({
            "image": it["image"].unsqueeze(0).to(device),
            "radar5": torch.zeros(1, 5, th, tw, device=device),
            "boxes": it["boxes"],
            "labels": it["labels"],
            "radar_pts": None,
            "seq_id": it["seq_id"],
            "stem": it["stem"],
        })

    # 1. Build GT trajectories across the 354 consecutive frames
    gt_meta = build_gt_trajectories(cached_val)
    n_tracks = len(set(m["gt_track_id"] for m in gt_meta))
    print(f"[Traj] Linked {len(gt_meta)} GT boxes into {n_tracks} persistent trajectories across {len(cached_val)} frames", flush=True)

    # 2. Eval Ref + 0.60+A + (0.90, 0.92) x (A, B, C10/20/30, D10/20/30)
    ref = eval_cfg(model, cached_val, device, tw, th, 0.0, False, 0, force_dense=True)
    ref_hits = ref.pop("gt_hit_flags")
    sm_flags = ref.pop("sm_flags")

    rows = []
    traj_audit = {}

    for athr in [0.90, 0.92]:
        cfgs = [
            ("A_Off_Off", False, 0),
            ("B_PosFB_Only", True, 0),
            ("C_Wakeup_10", False, 10),
            ("D_Both_10", True, 10),
            ("C_Wakeup_20", False, 20),
            ("D_Both_20", True, 20),
            ("C_Wakeup_30", False, 30),
            ("D_Both_30", True, 30),
        ]
        res_map, hit_map = {}, {}
        for name, pos_fb, wk in cfgs:
            r = eval_cfg(model, cached_val, device, tw, th, athr, pos_fb, wk, force_dense=False)
            hit_map[name] = r.pop("gt_hit_flags")
            r.pop("sm_flags")
            res_map[name] = r

        a_hits = hit_map["A_Off_Off"]
        b_hits = hit_map["B_PosFB_Only"]
        d10_hits = hit_map["D_Both_10"]
        missed_a = ref_hits & (~a_hits)
        sm_missed_a = missed_a & sm_flags
        a_tiles = res_map["A_Off_Off"]["active_tile_pct"]

        for name, pos_fb, wk in cfgs:
            r = res_map[name]
            h = hit_map[name]
            recov = int((missed_a & h).sum())
            sm_recov = int((sm_missed_a & h).sum())
            rows.append({
                "act_thr": athr,
                "Config": name,
                "Wakeup_N": wk,
                "Tiles(%)": r["active_tile_pct"],
                "ΔTiles_vs_A(%)": round(r["active_tile_pct"] - a_tiles, 2),
                "K_mean/p95/max": f"{r['k_mean']}/{r['k_p95']}/{r['k_max']}",
                "P2_Saved(%)": r["p2_gflops_saved_pct"],
                "Recall": r["recall"],
                "SmallRecall": r["small_recall"],
                "F1": r["f1"],
                "Recov_Total": f"{recov}/{int(missed_a.sum())} ({recov/max(int(missed_a.sum()),1)*100:.1f}%)",
                "Recov_Small": f"{sm_recov}/{int(sm_missed_a.sum())} ({sm_recov/max(int(sm_missed_a.sum()),1)*100:.1f}%)",
            })

        # Trajectory-level audit of EVERY box where D_Both_10 != B_PosFB_Only (especially D_Both_10 hits that B missed!)
        # Track whether B ever detected this gt_track_id in any STRICTLY EARLIER frame!
        b_seen_track_before = set()
        d_extra_cases = []
        b_extra_cases = []
        for idx, m in enumerate(gt_meta):
            tid = m["gt_track_id"]
            was_seen_by_b_earlier = tid in b_seen_track_before
            if d10_hits[idx] and (not b_hits[idx]):
                case = dict(m)
                case["in_ref_dense"] = bool(ref_hits[idx])
                case["in_A"] = bool(a_hits[idx])
                case["was_track_seen_by_B_earlier"] = was_seen_by_b_earlier
                case["is_brand_new_first_frame_of_track"] = (m["track_appearance_num"] == 1)
                case["category"] = (
                    "cold_start_first_appearance" if m["track_appearance_num"] == 1
                    else ("cold_start_never_detected_by_B_yet" if not was_seen_by_b_earlier else "re_acquired_previously_tracked_by_B")
                )
                d_extra_cases.append(case)
            elif b_hits[idx] and (not d10_hits[idx]):
                case = dict(m)
                case["was_track_seen_by_B_earlier"] = was_seen_by_b_earlier
                b_extra_cases.append(case)
            if b_hits[idx]:
                b_seen_track_before.add(tid)

        traj_audit[f"act_thr_{athr:.2f}"] = {
            "d10_only_count": len(d_extra_cases),
            "d10_only_small_count": sum(1 for c in d_extra_cases if c["is_small"]),
            "b_only_count": len(b_extra_cases),
            "d10_only_cases": d_extra_cases,
            "b_only_cases": b_extra_cases,
        }
        print(f"\n[Traj Audit act_thr={athr:.2f}] D10-only={len(d_extra_cases)} (small={sum(1 for c in d_extra_cases if c['is_small'])}), B-only={len(b_extra_cases)}", flush=True)
        for c in d_extra_cases:
            print(f"  -> seq={c['seq_id']} f={c['seq_frame']} tid={c['gt_track_id']} app#={c['track_appearance_num']} age={c['track_age_frames']} small={c['is_small']} area={c['area_px2']} cat={c['category']}", flush=True)

    # 3. Standalone Single-File ONNX Export (including Dynamic Batch K!)
    onnx_info = export_standalone_onnx(model, device, DST)

    # 4. Scan Drive datasets_raw for multimodal continuous RGB+Radar check
    drive_scan = scan_drive_multimodal()

    df = pd.DataFrame(rows)
    out_json = f"{DST}/results/exp1_audit_wakeup_sweep_report.json"
    out_md = f"{DST}/results/exp1_audit_wakeup_sweep_table.md"
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "n_val_frames": len(cached_val),
        "n_gt_boxes": len(gt_meta),
        "n_gt_tracks": n_tracks,
        "ref_dense_s4": ref,
        "wakeup_sweep_rows": rows,
        "trajectory_audit_D10_vs_B": traj_audit,
        "standalone_onnx_exports": onnx_info,
        "drive_datasets_scan": drive_scan,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Exp1 巡检周期扫参 (N=10/20/30) 与 D vs B 轨迹级核对报告\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
    print("\n" + df.to_markdown(index=False), flush=True)
    print(f"\nSAVED -> {out_json}, {out_md}", flush=True)


if __name__ == "__main__":
    main()
