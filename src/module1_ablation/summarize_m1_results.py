#!/usr/bin/env python3
"""Aggregate all *_summary.json files under results/ into a clean comparison CSV & Markdown table."""
import glob
import json
import os
import sys
import pandas as pd

RESULTS_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
json_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_summary.json")))
if not json_files:
    print(f"No *_summary.json found in {RESULTS_DIR}")
    sys.exit(0)

rows = []
for jf in json_files:
    with open(jf, "r", encoding="utf-8") as f:
        d = json.load(f)
    mact = d.get("active_mask_sweep", {}).get("thr_0.15", {})
    pc = d.get("per_class_iou", {})
    lat = d.get("latency_fp16", {})
    wk = d.get("weak_echo_fixed_fpr", {})
    rows.append({
        "Tag": d.get("tag", os.path.basename(jf)),
        "Stage": d.get("stage", ""),
        "Variant": d.get("variant", ""),
        "Radar5": d.get("use_radar", False),
        "Params(M)": d.get("params_M", 0.0),
        "Bin_mIoU": round(d.get("bin_miou", 0.0), 4),
        "Glob_mIoU": round(d.get("global_miou", 0.0), 4),
        "Dice": round(d.get("bin_dice", 0.0), 4),
        "XOR": round(d.get("bin_xor", 0.0), 4),
        "HD": round(d.get("bin_hd", 0.0), 4),
        "Buoy_IoU": round(pc.get("Buoy/Other", 0.0), 4) if "Buoy/Other" in pc else None,
        "SmallDyn_IoU": round(pc.get("SmallDyn", 0.0), 4) if "SmallDyn" in pc else None,
        "M_act_Area(%)": round(mact.get("active_area_ratio", 0.0) * 100.0, 2),
        "M_act_SmInst50(%)": round(mact.get("small_inst_hit50_rate", 0.0) * 100.0, 2),
        "WeakRec@FPR2(%)": round(wk.get("recall@fpr02", 0.0) * 100.0, 2),
        "FP16_Mean(ms)": round(lat.get("mean_ms", 0.0), 2),
        "FP16_P95(ms)": round(lat.get("p95_ms", 0.0), 2),
        "FPS": round(lat.get("fps", 0.0), 1),
    })

df = pd.DataFrame(rows)
out_csv = os.path.join(RESULTS_DIR, "m1_ablation_summary_table.csv")
out_md = os.path.join(RESULTS_DIR, "m1_ablation_summary_table.md")
df.to_csv(out_csv, index=False)
with open(out_md, "w", encoding="utf-8") as f:
    f.write("# Module 1 三组控制变量消融实验汇总表\n\n")
    f.write(df.to_markdown(index=False))
    f.write("\n")
print(df.to_string(index=False))
print(f"\nSaved -> {out_csv} & {out_md}")
