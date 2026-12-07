#!/usr/bin/env python3
"""
Experiment 1 Follow-up: 2x2 Factorial Attribution Ablation (Fixed v0_base + Fixed S4 Temporal Verifier)
Strictly isolates the individual & synergistic contributions of:
  - Position Feedback (S4 -> S2 active tile injection)
  - Periodic Full-Frame Wakeup (every N=10 frames)

Groups (all sharing IDENTICAL trained weights & IDENTICAL S4 verifier):
  - Ref (Dense + S4)  : Full-frame dense P2 + S4 verifier (exact upper-bound oracle)
  - A (Off / Off)     : Block-sparse P2 + S4 verifier, NO pos_fb, NO wakeup
  - B (PosFB Only)    : Block-sparse P2 + S4 verifier, ON pos_fb, NO wakeup
  - C (Wakeup Only)   : Block-sparse P2 + S4 verifier, NO pos_fb, ON wakeup (N=10)
  - D (Both On)       : Block-sparse P2 + S4 verifier, ON pos_fb, ON wakeup (N=10)

Also exports ONNX models (S2 backbone, full dense S2+P2, and P2 block head) for Jetson Orin trtexec P95 testing.
"""
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
import numpy as np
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
    """Load ONLY val split preserving exact same contiguous clip selection as Exp 1."""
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


@torch.no_grad()
def eval_single_config(
    model,
    cached_val,
    device,
    tw: int,
    th: int,
    act_thresh: float,
    tile_size: int = 32,
    halo: int = 4,
    score_thresh: float = 0.30,
    use_pos_fb: bool = False,
    wakeup_interval: int = 0,
    force_dense: bool = False,
):
    verifier = ObservabilityClosedLoopVerifier(
        img_w=tw, img_h=th, stride=4, tile_size=tile_size,
        vis_high=0.45, vis_med=score_thresh, wakeup_interval=wakeup_interval,
    )
    dense_gflops = model.estimate_p2_gflops(th // 4, tw // 4, n_active_tiles=None)

    preds, e2e_ms, p2_ms, s4_ms, ratios, gflops_list = [], [], [], [], [], []
    fb_only_extra_tiles = []
    prev_seq = None

    for item in cached_val:
        if item["seq_id"] != prev_seq:
            verifier.reset()
            prev_seq = item["seq_id"]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if force_dense:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                f_fg, f_bg, _ = model.forward_s2(item["image"], item["radar5"])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                obj, reg, cls = model.p2_head(f_fg, f_bg)
                bx, sc, lb = decode_dense_predictions(
                    {"obj_logits": obj, "reg_pred": reg, "cls_logits": cls}, score_thresh=score_thresh
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            tp1 = time.perf_counter()
            p2_t = (tp1 - tp0) * 1000.0
            ratio = 1.0
            gf = dense_gflops
        else:
            fb_mask = verifier.get_feedback_tile_mask(device) if use_pos_fb else None
            do_wakeup = verifier.should_full_wakeup() if wakeup_interval > 0 else False
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                sp = model.forward_block_sparse(
                    item["image"], item["radar5"],
                    act_thresh=act_thresh, tile_size=tile_size, halo=halo,
                    feedback_tile_mask=fb_mask, force_full=do_wakeup, score_thresh=score_thresh,
                )
            bx, sc, lb = sp["boxes"], sp["scores"], sp["labels"]
            p2_t = sp["p2_ms"]
            ratio = sp["active_tile_ratio"]
            gf = sp["p2_gflops"]
            if fb_mask is not None and not do_wakeup:
                fb_only_extra_tiles.append(float(fb_mask.float().mean().item()))

        ts4_0 = time.perf_counter()
        out_bx, out_sc, out_lb, _ = verifier.step(
            bx.cpu().numpy(), sc.cpu().numpy(), lb.cpu().numpy(), radar_pts=item["radar_pts"]
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()

        e2e_ms.append((t_end - t0) * 1000.0)
        p2_ms.append(p2_t)
        s4_ms.append((t_end - ts4_0) * 1000.0)
        ratios.append(ratio)
        gflops_list.append(gf)
        preds.append({"boxes": out_bx, "scores": out_sc, "labels": out_lb})

    ev = evaluate_predictions_on_sequence(cached_val, preds)
    e2e_arr = np.array(e2e_ms, dtype=np.float64)
    mean_gf = float(np.mean(gflops_list))
    return {
        "recall": round(ev["recall"], 4),
        "small_recall": round(ev["small_recall"], 4),
        "precision": round(ev["precision"], 4),
        "f1": round(ev["f1"], 4),
        "tp": ev["tp"],
        "fp": ev["fp"],
        "fn": ev["fn"],
        "gt_total": ev["gt_total"],
        "small_total": ev["small_total"],
        "active_tile_pct": round(float(np.mean(ratios) * 100.0), 2),
        "p2_gflops": round(mean_gf, 2),
        "p2_gflops_saved_pct": round((1.0 - mean_gf / max(dense_gflops, 1e-6)) * 100.0, 2),
        "p2_mean_ms": round(float(np.mean(p2_ms)), 2),
        "s4_mean_ms": round(float(np.mean(s4_ms)), 2),
        "e2e_mean_ms": round(float(e2e_arr.mean()), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_arr, 95)), 2),
        "gt_hit_flags": ev["gt_hit_flags"],
        "sm_flags": ev["sm_flags"],
    }


def export_edge_onnx(model, device, out_dir):
    """Export S2+P2 dense ONNX and standalone P2 block head ONNX for Jetson Orin trtexec --fp16."""
    model.eval()
    wdir = os.path.join(out_dir, "weights")
    os.makedirs(wdir, exist_ok=True)
    exported = {}

    class _S2Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            f_fg, f_bg, act = self.m.forward_s2(x, None)
            return f_fg, f_bg, torch.sigmoid(act)

    class _FullWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            o = self.m(x, None)
            return o["act_logits"], o["obj_logits"], o["reg_pred"], o["cls_logits"]

    class _P2BlockWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.p2 = m.p2_head
        def forward(self, fg_blk, bg_blk):
            return self.p2(fg_blk, bg_blk)

    x_1024 = torch.randn(1, 3, 768, 1024, device=device)
    fg_blk = torch.randn(8, 64, 40, 40, device=device)
    bg_blk = torch.randn(8, 64, 40, 40, device=device)

    for name, wrap, inp, in_names, out_names in [
        ("exp1_v0base_s2_1024x768.onnx", _S2Wrap(model), (x_1024,), ["image"], ["F_fg", "F_bg", "act_prob"]),
        ("exp1_v0base_full_dense_1024x768.onnx", _FullWrap(model), (x_1024,), ["image"], ["act_logits", "obj_logits", "reg_pred", "cls_logits"]),
        ("exp1_p2_block_head_8x40x40.onnx", _P2BlockWrap(model), (fg_blk, bg_blk), ["fg_blocks", "bg_blocks"], ["obj", "reg", "cls"]),
    ]:
        p = os.path.join(wdir, name)
        try:
            torch.onnx.export(wrap, inp, p, input_names=in_names, output_names=out_names, opset_version=18)
            sz_mb = os.path.getsize(p) / 1e6
            exported[name] = f"{p} ({sz_mb:.2f} MB)"
            print(f"[ONNX] Exported {name} ({sz_mb:.2f} MB)", flush=True)
        except Exception as e:
            print(f"[ONNX] Warning exporting {name}: {e}", flush=True)
    return exported


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 2x2 Factorial Attribution Ablation on {torch.cuda.get_device_name(0)} ===", flush=True)

    # Load ONLY val sequential video clips (354 consecutive SeaDronesSee UAV frames!)
    va, nc = collect_seadronessee_val_only("/content/data/seadronessee", max_val=355)
    val_ds = SeqDetDataset(va, img_size=(1024, 768), num_classes=nc, dataset_type="seadronessee", augment=False)
    tw, th = val_ds.img_size

    model = V0BaseClosedLoopDetector(
        num_classes=nc, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
    ).to(device)
    wpath = f"{DST}/weights/exp1_v0base_seadronessee_fixed.pth"
    model.load_state_dict(torch.load(wpath, map_location=device, weights_only=False)["model"])
    model.eval()

    # Preload val frames onto GPU to eliminate I/O jitter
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

    # Warmup GPU
    for _ in range(20):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(cached_val[0]["image"], cached_val[0]["radar5"])
            _ = model.forward_block_sparse(cached_val[0]["image"], cached_val[0]["radar5"], act_thresh=0.60, tile_size=32, halo=4)
    torch.cuda.synchronize()

    # Reference Oracle: Full-Frame Dense P2 + exact same S4 temporal verifier
    ref = eval_single_config(model, cached_val, device, tw, th, act_thresh=0.0, force_dense=True)
    ref_hits = ref.pop("gt_hit_flags")
    sm_flags = ref.pop("sm_flags")
    print(
        f"[REF Dense+S4] Rec={ref['recall']:.4f} SmRec={ref['small_recall']:.4f} "
        f"Prec={ref['precision']:.4f} F1={ref['f1']:.4f} | Tiles=100% | E2E={ref['e2e_mean_ms']}ms (p95={ref['e2e_p95_ms']}ms)",
        flush=True,
    )

    summary_rows = []
    full_json = {"gpu": torch.cuda.get_device_name(0), "n_val_frames": len(cached_val), "ref_dense_s4": ref, "sweeps": {}}

    for athr in [0.60, 0.85, 0.90, 0.92]:
        cfg_results = {}
        hit_maps = {}
        for key, pos_fb, wk_int in [
            ("A_Off_Off", False, 0),
            ("B_PosFB_Only", True, 0),
            ("C_Wakeup_Only", False, 10),
            ("D_Both_On", True, 10),
        ]:
            r = eval_single_config(
                model, cached_val, device, tw, th,
                act_thresh=athr, tile_size=32, halo=4, score_thresh=0.30,
                use_pos_fb=pos_fb, wakeup_interval=wk_int, force_dense=False,
            )
            hit_maps[key] = r.pop("gt_hit_flags")
            r.pop("sm_flags")
            cfg_results[key] = r

        # Exact attribution relative to Group A (Off/Off) and Ref (Dense+S4)
        a_hits = hit_maps["A_Off_Off"]
        missed_by_a = ref_hits & (~a_hits)
        sm_missed_by_a = missed_by_a & sm_flags
        a_tiles = cfg_results["A_Off_Off"]["active_tile_pct"]

        print(f"\n=== 2x2 FACTORIAL ATTRIBUTION [act_thr={athr:.2f} | Missed_by_A={int(missed_by_a.sum())} (Small={int(sm_missed_by_a.sum())})] ===", flush=True)
        for key in ["A_Off_Off", "B_PosFB_Only", "C_Wakeup_Only", "D_Both_On"]:
            r = cfg_results[key]
            h = hit_maps[key]
            recov = int((missed_by_a & h).sum())
            sm_recov = int((sm_missed_by_a & h).sum())
            recov_pct = round(recov / max(int(missed_by_a.sum()), 1) * 100.0, 2)
            sm_recov_pct = round(sm_recov / max(int(sm_missed_by_a.sum()), 1) * 100.0, 2)
            dtiles = round(r["active_tile_pct"] - a_tiles, 2)
            r["delta_tiles_vs_A"] = dtiles
            r["missed_by_A"] = int(missed_by_a.sum())
            r["small_missed_by_A"] = int(sm_missed_by_a.sum())
            r["recovered_vs_A"] = recov
            r["recovery_pct_vs_A"] = recov_pct
            r["small_recovered_vs_A"] = sm_recov
            r["small_recovery_pct_vs_A"] = sm_recov_pct

            print(
                f"  {key:13s} | Tiles={r['active_tile_pct']:5.2f}% (Δ{dtiles:+5.2f}%) | GFLOPs={r['p2_gflops']:5.1f}G (-{r['p2_gflops_saved_pct']:4.1f}%) "
                f"| Rec={r['recall']:.4f} SmRec={r['small_recall']:.4f} Prec={r['precision']:.4f} F1={r['f1']:.4f} "
                f"| Recov={recov:3d}/{int(missed_by_a.sum()):3d} ({recov_pct:5.1f}%) SmRecov={sm_recov:3d}/{int(sm_missed_by_a.sum()):3d} ({sm_recov_pct:5.1f}%) "
                f"| E2E={r['e2e_mean_ms']}ms (p95={r['e2e_p95_ms']}ms)",
                flush=True,
            )
            summary_rows.append({
                "act_thr": athr,
                "Group": key,
                "PosFB": "ON" if "PosFB" in key or "Both" in key else "OFF",
                "Wakeup10": "ON" if "Wakeup" in key or "Both" in key else "OFF",
                "Tiles(%)": r["active_tile_pct"],
                "ΔTiles_vs_A(%)": dtiles,
                "P2_GFLOPs_Saved(%)": r["p2_gflops_saved_pct"],
                "Recall": r["recall"],
                "SmallRecall": r["small_recall"],
                "Precision": r["precision"],
                "F1": r["f1"],
                "Missed_by_A": int(missed_by_a.sum()),
                "Recov_Total": f"{recov}/{int(missed_by_a.sum())} ({recov_pct:.1f}%)",
                "Recov_Small": f"{sm_recov}/{int(sm_missed_by_a.sum())} ({sm_recov_pct:.1f}%)",
                "E2E_Mean(ms)": r["e2e_mean_ms"],
                "E2E_P95(ms)": r["e2e_p95_ms"],
            })
        full_json["sweeps"][f"act_thr_{athr:.2f}"] = cfg_results

    # Export ONNX weights for Jetson Orin trtexec P95 testing
    full_json["onnx_exports"] = export_edge_onnx(model, device, DST)

    out_json = f"{DST}/results/exp1_2x2_attribution_report.json"
    out_md = f"{DST}/results/exp1_2x2_attribution_table.md"
    out_csv = f"{DST}/results/exp1_2x2_attribution_table.csv"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2, ensure_ascii=False)
    df = pd.DataFrame(summary_rows)
    df.to_csv(out_csv, index=False)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Experiment 1: 2×2 因子拆解对照表（固定 `v0_base` + S4 时序核验，GPU: `{full_json['gpu']}`）\n\n")
        f.write(f"- **参考基准 (`Dense Full-Frame + S4`)**: Recall=`{ref['recall']}`, SmallRecall=`{ref['small_recall']}`, Precision=`{ref['precision']}`, F1=`{ref['f1']}`, E2E Mean=`{ref['e2e_mean_ms']}ms`, P95=`{ref['e2e_p95_ms']}ms`\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
    print(f"\nSAVED -> {out_json}, {out_md}, {out_csv}", flush=True)


if __name__ == "__main__":
    main()
