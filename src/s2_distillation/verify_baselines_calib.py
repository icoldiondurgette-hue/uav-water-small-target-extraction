#!/usr/bin/env python3
"""
Step 0: Re-verify Teacher (v0_base, 0.60+A) and Old Student (S2_best.pth, act_thr=0.75)
on calib (413 frames, 2,310 small targets) using Exp2's exact evaluation pipeline.
"""
import json
import os
import sys
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from p2_block_detector import V0BaseClosedLoopDetector
from student_model import LightS2StudentDetector
from eval_and_trt_exp2 import preload_split, run_eval_mode_pytorch
from train_eval_exp1_closedloop import seed_everything

EXP2_DIR = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2_s2_distillation"
TEACHER_CKPT = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights/exp1_v0base_seadronessee_fixed.pth"
OLD_S2_CKPT = os.path.join(EXP2_DIR, "weights", "S2_best.pth")
OUT_DIR = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3"


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(EXP2_DIR, "split_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    num_classes = manifest["num_classes"]
    calib_recs = manifest["splits"]["calib"]
    calib_cached = preload_split(calib_recs, num_classes, device)

    n_frames = len(calib_cached)
    n_small = 0
    for it in calib_cached:
        bx = it["boxes"]
        if len(bx) > 0:
            areas = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            n_small += int((areas <= 1024.0).sum())
    print(f"[Check] calib frames={n_frames} (expect 413), small_targets={n_small} (expect 2310)", flush=True)
    assert n_frames == 413, f"Expected 413 calib frames, got {n_frames}"
    assert n_small == 2310, f"Expected 2310 calib small targets, got {n_small}"

    # 1. Teacher v0_base @ 0.60 + A
    teacher = V0BaseClosedLoopDetector(
        num_classes=num_classes, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
    ).to(device)
    t_ck = torch.load(TEACHER_CKPT, map_location=device, weights_only=False)
    teacher.load_state_dict(t_ck["model"] if "model" in t_ck else t_ck, strict=True)
    teacher.eval()

    t_m, _, _, _ = run_eval_mode_pytorch(
        teacher, calib_cached, device, num_classes=num_classes,
        act_thresh=0.60, force_dense=False, score_thresh=0.30, warmup=10,
    )
    print(
        f"[Baseline Teacher T | 0.60+A on calib] SmRec={t_m['small_recall']:.4f} ({t_m['small_tp']}/{t_m['small_total']}) "
        f"| FP/f={t_m['fp_per_frame']:.3f} | AP_sm={t_m['AP_small']:.4f} | Tiles={t_m['active_tiles_mean']:.2f} "
        f"| A100 PyTorch P95={t_m['e2e_p95_ms']:.2f}ms",
        flush=True,
    )

    # 2. Old Student S2_best.pth @ act_thr=0.75
    s2 = LightS2StudentDetector(
        num_classes=num_classes, enc_channels=(24, 48, 96, 160), mid_dim=32, out_dim=64, head_dim=128, head_convs=4
    ).to(device)
    s2_ck = torch.load(OLD_S2_CKPT, map_location=device, weights_only=False)
    s2.load_state_dict(s2_ck["model"], strict=True)
    s2.eval()

    s2_m, _, _, _ = run_eval_mode_pytorch(
        s2, calib_cached, device, num_classes=num_classes,
        act_thresh=0.75, force_dense=False, score_thresh=0.30, warmup=10,
    )
    print(
        f"[Baseline Old S2_best | thr=0.75 on calib] SmRec={s2_m['small_recall']:.4f} ({s2_m['small_tp']}/{s2_m['small_total']}) "
        f"| FP/f={s2_m['fp_per_frame']:.3f} | AP_sm={s2_m['AP_small']:.4f} | Tiles={s2_m['active_tiles_mean']:.2f} "
        f"| A100 PyTorch P95={s2_m['e2e_p95_ms']:.2f}ms",
        flush=True,
    )

    out = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "calib_frames": n_frames,
        "calib_small_targets": n_small,
        "reference": {
            "teacher_small_recall": 0.6481,
            "teacher_fp_per_frame": 3.872,
            "old_s2_small_recall": 0.3844,
        },
        "teacher_060_A_calib": t_m,
        "old_s2_075_calib": s2_m,
        "delta_teacher_sm_rec_pp": round((t_m["small_recall"] - 0.6481) * 100.0, 3),
        "delta_teacher_fp": round(t_m["fp_per_frame"] - 3.872, 3),
        "delta_old_s2_sm_rec_pp": round((s2_m["small_recall"] - 0.3844) * 100.0, 3),
    }
    os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
    out_p = os.path.join(OUT_DIR, "results", "baseline_calib_check.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
