#!/usr/bin/env python3
"""
Generate reproducible CSV tables and publication-grade summary figures directly from
the verified experiment JSON/CSV outputs stored in results/.
"""
import json
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_M1 = os.path.join(REPO, "results", "module1")
RES_E1 = os.path.join(REPO, "results", "exp1_closedloop")
FIG_DIR = os.path.join(REPO, "experiments", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["figure.dpi"] = 180
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def build_exp2_csvs():
    with open(os.path.join(RES_E1, "exp1_closedloop_seadronessee_report.json"), "r", encoding="utf-8") as f:
        r_norm = json.load(f)
    with open(os.path.join(RES_E1, "exp1_closedloop_seadronessee_stress_report.json"), "r", encoding="utf-8") as f:
        r_str = json.load(f)

    rows = []
    merged = {}
    merged.update(r_norm)
    merged.update(r_str["stress_reports"])
    for key in sorted(merged.keys()):
        d = merged[key]
        thr = d["act_thresh"]
        acc = d["miss_and_recovery_accounting"]
        for m_key, m_name in [
            ("mode1_dense", "Mode1_Dense"),
            ("mode2_sparse_nofb", "Mode2_Sparse_NoFB"),
            ("mode3_sparse_closedloop", "Mode3_Sparse_ClosedLoop"),
        ]:
            m = d[m_key]
            rows.append({
                "act_thr": thr,
                "Mode": m_name,
                "Active_Tiles(%)": m["active_tile_pct"],
                "P2_GFLOPs": round(m["p2_gflops"], 2),
                "P2_GFLOPs_Saved(%)": round(m.get("p2_gflops_saved_pct", 0.0), 2),
                "Recall": m["recall"],
                "SmallRecall": m["small_recall"],
                "Precision": m["precision"],
                "F1": m["f1"],
                "Missed_by_M2": acc["missed_by_m2_vs_m1"],
                "Small_Missed_by_M2": acc["small_missed_by_m2"],
                "Recov_by_M3": acc["recovered_by_m3"],
                "Small_Recov_by_M3": acc["small_recovered_by_m3"],
                "L4_PyTorch_Mean(ms)": m["latency"]["mean_ms"],
                "L4_PyTorch_P95(ms)": m["latency"]["p95_ms"],
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(REPO, "experiments", "exp02_block_sparse_p2_and_stress", "exp02_3mode_summary.csv"),
        index=False,
    )

    prof_rows = []
    for res, p in r_str["p2_conv_profiling"].items():
        prof_rows.append({"Resolution": res, **p})
    pd.DataFrame(prof_rows).to_csv(
        os.path.join(REPO, "experiments", "exp02_block_sparse_p2_and_stress", "exp02_p2_conv_profiling.csv"),
        index=False,
    )


def build_exp5_csv():
    with open(os.path.join(RES_E1, "l4_trt_fp16_e2e_p95_report.json"), "r", encoding="utf-8") as f:
        trt = json.load(f)
    pd.DataFrame(trt["results"]).to_csv(
        os.path.join(REPO, "experiments", "exp05_trt_e2e_p95_and_onnx_package", "exp05_l4_trt_e2e_summary.csv"),
        index=False,
    )


def plot_fig1_m1_pareto():
    df = pd.read_csv(os.path.join(RES_M1, "m1_ablation_summary_table.csv"))
    lars = df[df["Stage"] == "lars"].copy()
    ws = df[df["Stage"] == "waterscenes"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: LaRS Accuracy vs A100 FP16 P95 Latency
    ax = axes[0]
    colors = {"v0_base": "#1f77b4", "v1_freq": "#ff7f0e", "v2_lrformer": "#2ca02c"}
    for _, r in lars.iterrows():
        v = r["Variant"]
        ax.scatter(r["FP16_P95(ms)"], r["Bin_mIoU"] * 100, s=r["Params(M)"] * 28 + 60,
                   color=colors[v], alpha=0.88, edgecolors="black", linewidth=1.0, zorder=4)
        offset_y = 0.25 if v != "v1_freq" else -0.45
        ax.annotate(
            f"{v}\n({r['Params(M)']:.2f}M, SmInst50={r['M_act_SmInst50(%)']:.1f}%)",
            (r["FP16_P95(ms)"], r["Bin_mIoU"] * 100),
            textcoords="offset points", xytext=(6, 8 if offset_y > 0 else -24),
            fontsize=8.5, fontweight="bold" if v == "v0_base" else "normal",
        )
    ax.set_title("Exp 1A: LaRS v1.0.0 Full — Accuracy vs A100 FP16 P95", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("A100 FP16 P95 Latency (ms)  [Lower is Faster]")
    ax.set_ylabel("Binary mIoU (%)")
    ax.set_xlim(14, 46)
    ax.set_ylim(87.2, 91.2)

    # Right: WaterScenes RGB vs RGB+Radar5 WeakRec@FPR2
    ax2 = axes[1]
    variants = ["v0_base", "v1_freq", "v2_lrformer"]
    rgb_vals = [ws[(ws["Variant"] == v) & (ws["Radar5"] == False)]["WeakRec@FPR2(%)"].values[0] for v in variants]
    rad_vals = [ws[(ws["Variant"] == v) & (ws["Radar5"] == True)]["WeakRec@FPR2(%)"].values[0] for v in variants]
    x = np.arange(len(variants))
    w = 0.34
    b1 = ax2.bar(x - w / 2, rgb_vals, w, label="RGB Only", color="#7aa6c2", edgecolor="black", linewidth=0.7)
    b2 = ax2.bar(x + w / 2, rad_vals, w, label="RGB + 4D Radar5", color="#1f77b4", edgecolor="black", linewidth=0.7)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(variants)
    ax2.set_ylim(84, 96)
    ax2.set_ylabel("WeakRec@FPR2 (%)")
    ax2.set_title("Exp 1B: WaterScenes — RGB vs RGB+Radar5 Weak-Target Recall", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_m1_backbone_pareto.png"))
    plt.close()


def plot_fig2_2x2_attribution():
    with open(os.path.join(RES_E1, "exp1_2x2_attribution_report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    s92 = rep["sweeps"]["act_thr_0.92"]
    groups = ["A_Off_Off", "B_PosFB_Only", "C_Wakeup_Only", "D_Both_On"]
    labels = ["A: Off / Off\n(No FB, No Wk)", "B: PosFB Only\n(S4->S2 Only)", "C: Wakeup Only\n(N=10 Only)", "D: Both On\n(PosFB + Wk10)"]
    sm_recov = [s92[g]["small_recovery_pct_vs_A"] for g in groups]
    tot_recov = [s92[g]["recovery_pct_vs_A"] for g in groups]
    dtiles = [s92[g]["delta_tiles_vs_A"] for g in groups]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(groups))
    w = 0.35

    ax = axes[0]
    b1 = ax.bar(x - w / 2, tot_recov, w, label="Total Miss Recovery (of 127)", color="#4c78a8", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x + w / 2, sm_recov, w, label="Small-Target Recovery (of 100)", color="#f58518", edgecolor="black", linewidth=0.7)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Recovery of Group-A Misses (%)")
    ax.set_title("Exp 3 (act_thr=0.92): Miss Recovery by Factor", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)

    ax2 = axes[1]
    bar_colors = ["#bab0ac", "#f58518", "#54a24b", "#4c78a8"]
    bars = ax2.bar(x, dtiles, 0.5, color=bar_colors, edgecolor="black", linewidth=0.7)
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        tot_t = s92[groups[idx]]["active_tile_pct"]
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"+{h:.2f}%\n(Total {tot_t:.1f}%)",
                 ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 24)
    ax2.set_ylabel("Extra Active Tiles vs Group A (%)")
    ax2.set_title("Exp 3 (act_thr=0.92): Extra Active Tile Cost", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_exp3_2x2_attribution.png"))
    plt.close()


def plot_fig3_wakeup_kp95():
    with open(os.path.join(RES_E1, "exp1_audit_wakeup_sweep_report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    rows = [r for r in rep["wakeup_sweep_rows"] if abs(r["act_thr"] - 0.92) < 1e-6]
    order = ["A_Off_Off", "B_PosFB_Only", "D_Both_10", "D_Both_20", "D_Both_30"]
    rmap = {r["Config"]: r for r in rows}

    labels = ["A\n(Off/Off)", "B\n(PosFB Only)", "D (N=10)\n(10% Full)", "D (N=20)\n(5% Full)", "D (N=30)\n(3.3% Full)"]
    k_mean = [float(rmap[c]["K_mean/p95/max"].split("/")[0]) for c in order]
    k_p95 = [int(rmap[c]["K_mean/p95/max"].split("/")[1]) for c in order]
    sm_rec = [rmap[c]["SmallRecall"] * 100 for c in order]

    fig, ax1 = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(order))
    w = 0.34
    b1 = ax1.bar(x - w / 2, k_mean, w, label="Active Tiles K (Mean, /48)", color="#72b7b2", edgecolor="black", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, k_p95, w, label="Active Tiles K (P95, /48)", color="#e45756", edgecolor="black", linewidth=0.7)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}" if h >= 10 else f"{h:.1f}",
                 ha="center", va="bottom", fontsize=8)
    ax1.axhline(48, color="#b22222", linestyle="--", linewidth=1.0, alpha=0.7, label="Full-Frame Cap (48 tiles)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Active Tiles K (out of 48)")
    ax1.set_ylim(0, 56)

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(x, sm_rec, color="#1f77b4", marker="o", linewidth=2.2, markersize=7, label="Small-Target Recall (%)")
    for xi, sr in zip(x, sm_rec):
        ax2.annotate(f"{sr:.2f}%", (xi, sr), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
    ax2.set_ylabel("Small-Target Recall (%)", color="#1f77b4")
    ax2.set_ylim(85.5, 95.0)

    ax1.set_title("Exp 4 (act_thr=0.92): Wakeup Period N Sweep — K_p95 Inflection at N=30", fontsize=10.5, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_exp4_wakeup_kp95.png"))
    plt.close()


def plot_fig4_trt_e2e():
    with open(os.path.join(RES_E1, "l4_trt_fp16_e2e_p95_report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    res = rep["results"]
    labels = ["Dense + S4\n(Baseline)", "0.60 + A\n(Default Sparse)", "0.92 + B\n(PosFB Only)", "0.92 + D (N=30)\n(PosFB + Wk30)"]
    x = np.arange(len(res))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Left: Full-Frame Mean / P95 / P99
    ax = axes[0]
    w = 0.25
    means = [r["e2e_mean_ms"] for r in res]
    p95s = [r["e2e_p95_ms"] for r in res]
    p99s = [r["e2e_p99_ms"] for r in res]
    b1 = ax.bar(x - w, means, w, label="E2E Mean", color="#72b7b2", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x, p95s, w, label="E2E P95", color="#1f77b4", edgecolor="black", linewidth=0.7)
    b3 = ax.bar(x + w, p99s, w, label="E2E P99", color="#e45756", edgecolor="black", linewidth=0.7)
    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 28.5)
    ax.set_ylabel("Latency (ms) — L4 TRT 11.5 TF32")
    ax.set_title("Exp 5: True Full-Frame E2E Latency (1024x768, 354 Frames)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)

    # Right: Stacked Mean Stage Breakdown (Amdahl Profile)
    ax2 = axes[1]
    s2_ref = res[1]["stage_s2_mean_ms"]
    s2_vals = [s2_ref, res[1]["stage_s2_mean_ms"], res[2]["stage_s2_mean_ms"], res[3]["stage_s2_mean_ms"]]
    p2_vals = [res[0]["stage_trt_mean_ms"] - s2_ref, res[1]["stage_p2_mean_ms"], res[2]["stage_p2_mean_ms"], res[3]["stage_p2_mean_ms"]]
    gather_vals = [0.0, res[1]["stage_gather_mean_ms"], res[2]["stage_gather_mean_ms"], res[3]["stage_gather_mean_ms"]]
    nms_vals = [res[0]["stage_decode_nms_mean_ms"], res[1]["stage_merge_nms_mean_ms"], res[2]["stage_merge_nms_mean_ms"], res[3]["stage_merge_nms_mean_ms"]]
    s4_vals = [r["stage_s4_mean_ms"] for r in res]

    bw = 0.48
    p_s2 = np.array(s2_vals)
    p_ga = np.array(gather_vals)
    p_p2 = np.array(p2_vals)
    p_nm = np.array(nms_vals)
    p_s4 = np.array(s4_vals)

    ax2.bar(x, p_s2, bw, label="S2 Backbone (v0_base)", color="#4c78a8", edgecolor="black", linewidth=0.6)
    ax2.bar(x, p_ga, bw, bottom=p_s2, label="GPU Unfold Gather", color="#b279a2", edgecolor="black", linewidth=0.6)
    ax2.bar(x, p_p2, bw, bottom=p_s2 + p_ga, label="P2 Head (Dense vs Dyn-K)", color="#f58518", edgecolor="black", linewidth=0.6)
    ax2.bar(x, p_nm, bw, bottom=p_s2 + p_ga + p_p2, label="Decode / Merge + NMS", color="#54a24b", edgecolor="black", linewidth=0.6)
    ax2.bar(x, p_s4, bw, bottom=p_s2 + p_ga + p_p2 + p_nm, label="S4 Temporal Verifier", color="#eeca3b", edgecolor="black", linewidth=0.6)

    for i in range(len(res)):
        tot = p_s2[i] + p_ga[i] + p_p2[i] + p_nm[i] + p_s4[i]
        ax2.text(x[i], tot + 0.35, f"Total {tot:.2f}ms\n(P2={p_p2[i]:.2f}ms)", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 26.5)
    ax2.set_ylabel("Mean Stage Latency (ms)")
    ax2.set_title("Exp 5: Stage Breakdown (P2: 4.33 -> 1.36ms, S2=77% Bottleneck)", fontsize=10, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_exp5_trt_e2e_breakdown.png"))
    plt.close()


if __name__ == "__main__":
    build_exp2_csvs()
    build_exp5_csv()
    plot_fig1_m1_pareto()
    plot_fig2_2x2_attribution()
    plot_fig3_wakeup_kp95()
    plot_fig4_trt_e2e()
    print("ALL_EXPERIMENT_ARTIFACTS_GENERATED_OK")
