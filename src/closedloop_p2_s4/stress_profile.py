#!/usr/bin/env python3
"""Stress test aggressive act_thresh (0.75/0.85/0.92) for Mode 2 misses vs Mode 3 feedback recovery + P2 conv profiling."""
import json
import sys
import time
import numpy as np
import torch

DST = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop"
sys.path.insert(0, DST)
from p2_block_detector import V0BaseClosedLoopDetector
from train_eval_exp1_closedloop import SeqDetDataset, collect_records, run_3mode_benchmark

device = torch.device("cuda")
tr, va, nc = collect_records("seadronessee", "/content/data/seadronessee", 100, 355)
val_ds = SeqDetDataset(va, img_size=(1024, 768), num_classes=nc, dataset_type="seadronessee", augment=False)

model = V0BaseClosedLoopDetector(
    num_classes=nc, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
).to(device)
model.load_state_dict(
    torch.load(f"{DST}/weights/exp1_v0base_seadronessee_fixed.pth", map_location=device, weights_only=False)["model"]
)
model.eval()

stress_reports = {}
for athr in [0.75, 0.85, 0.92]:
    rep = run_3mode_benchmark(
        model, val_ds, device, use_radar=False,
        act_thresh=athr, tile_size=32, halo=4,
        score_thresh=0.30, wakeup_interval=10,
    )
    stress_reports[f"act_thr_{athr:.2f}"] = rep
    m1, m2, m3 = rep["mode1_dense"], rep["mode2_sparse_nofb"], rep["mode3_sparse_closedloop"]
    acc = rep["miss_and_recovery_accounting"]
    print(
        f"[STRESS act_thr={athr:.2f}] M2 Tiles={m2['active_tile_pct']}% (-{m2['p2_gflops_saved_pct']}% GFLOPs) "
        f"Rec={m2['recall']:.4f} SmRec={m2['small_recall']:.4f} | "
        f"M3 Tiles={m3['active_tile_pct']}% Rec={m3['recall']:.4f} SmRec={m3['small_recall']:.4f} "
        f"Prec={m3['precision']:.4f} F1={m3['f1']:.4f} | "
        f"Missed_by_M2={acc['missed_by_m2_vs_m1']} -> Recovered_by_M3={acc['recovered_by_m3']} ({acc['recovery_rate_pct']}%) | "
        f"SmallMissed={acc['small_missed_by_m2']} -> SmallRecov={acc['small_recovered_by_m3']}",
        flush=True,
    )

print("\n=== Pure P2 Conv-Only Speedup vs GFLOPs at 1024x768 & 1920x1080 (20% active tiles) ===", flush=True)
prof = {}
for (W, H) in [(1024, 768), (1920, 1080)]:
    H4, W4 = H // 4, W // 4
    fg_full = torch.randn(1, 64, H4, W4, device=device, dtype=torch.float16)
    bg_full = torch.randn(1, 64, H4, W4, device=device, dtype=torch.float16)
    Gh, Gw = (H4 + 31) // 32, (W4 + 31) // 32
    n_act = max(1, int(Gh * Gw * 0.20))
    fg_blk = torch.randn(n_act, 64, 40, 40, device=device, dtype=torch.float16)
    bg_blk = torch.randn(n_act, 64, 40, 40, device=device, dtype=torch.float16)

    def _bench(fn):
        for _ in range(20):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(ts)), float(np.percentile(ts, 95))

    d_m, d_p95 = _bench(lambda: model.p2_head(fg_full, bg_full))
    s_m, s_p95 = _bench(lambda: model.p2_head(fg_blk, bg_blk))
    g_d = model.estimate_p2_gflops(H4, W4, None)
    g_s = model.estimate_p2_gflops(H4, W4, n_act, 32, 4)
    prof[f"{W}x{H}"] = {
        "dense_p2_conv_ms": round(d_m, 2), "dense_p2_p95_ms": round(d_p95, 2), "dense_p2_gflops": round(g_d, 2),
        "sparse20_p2_conv_ms": round(s_m, 2), "sparse20_p2_p95_ms": round(s_p95, 2), "sparse20_p2_gflops": round(g_s, 2),
        "p2_conv_speedup": round(d_m / s_m, 2), "gflops_saved_pct": round((1 - g_s / g_d) * 100, 1),
    }
    print(
        f"  Res {W}x{H} (P2={W4}x{H4}, 20% tiles={n_act}/{Gh*Gw}): "
        f"Dense P2 Conv={d_m:.2f}ms (p95={d_p95:.2f}ms, {g_d:.1f}G) vs "
        f"Block-Sparse P2 Conv={s_m:.2f}ms (p95={s_p95:.2f}ms, {g_s:.1f}G) -> "
        f"{d_m/s_m:.2f}x P2-Conv Speedup, -{(1-g_s/g_d)*100:.1f}% GFLOPs!",
        flush=True,
    )

out_obj = {"stress_reports": stress_reports, "p2_conv_profiling": prof}
with open(f"{DST}/results/exp1_closedloop_seadronessee_stress_report.json", "w", encoding="utf-8") as f:
    json.dump(out_obj, f, indent=2, ensure_ascii=False)
print("SAVED stress_report.json OK", flush=True)
