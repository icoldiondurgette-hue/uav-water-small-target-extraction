#!/usr/bin/env python3
"""
Single final confirmation evaluation on the untouched independent `eval` split (412 frames, 2,303 small targets)
after final checkpoint & act_thr are locked on `calib`.
"""
import argparse
import json
import os
import sys
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from student_model import LightS2StudentDetector
from mnv3_student import MobileNetV3SmallStudentDetector
from eval_and_trt_exp2 import preload_split, run_eval_mode_pytorch, extract_dense_small_pred_tiles
from train_eval_exp1_closedloop import seed_everything

EXP2_DIR = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2_s2_distillation"


def build_student(arch: str, num_classes: int, mid_dim: int = 64):
    if arch == "dsconv":
        return LightS2StudentDetector(
            num_classes=num_classes, enc_channels=(24, 48, 96, 160), mid_dim=32, out_dim=64, head_dim=128, head_convs=4
        )
    elif arch == "mnv3_small":
        return MobileNetV3SmallStudentDetector(
            num_classes=num_classes, mid_dim=mid_dim, out_dim=64, head_dim=128, head_convs=4, pretrained=False
        )
    raise ValueError(f"Unknown arch: {arch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["dsconv", "mnv3_small"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--act-thr", type=float, required=True)
    ap.add_argument("--mid-dim", type=int, default=64)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(EXP2_DIR, "split_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    num_classes = manifest["num_classes"]

    eval_cached = preload_split(manifest["splits"]["eval"], num_classes, device)
    model = build_student(args.arch, num_classes=num_classes, mid_dim=args.mid_dim).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    model.eval()

    tot_p = sum(p.numel() for p in model.parameters()) / 1e6
    p2_p = sum(p.numel() for p in model.p2_head.parameters()) / 1e6

    dense_tiles = extract_dense_small_pred_tiles(model, eval_cached)
    sparse_m, _, _, _ = run_eval_mode_pytorch(
        model, eval_cached, device, num_classes=num_classes,
        act_thresh=args.act_thr, force_dense=False, score_thresh=0.30,
        dense_small_pred_tiles=dense_tiles, warmup=15,
    )
    dense_m, _, _, _ = run_eval_mode_pytorch(
        model, eval_cached, device, num_classes=num_classes,
        force_dense=True, score_thresh=0.30,
        dense_small_pred_tiles=dense_tiles, warmup=15,
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    report = {
        "gpu": gpu_name,
        "latency_note": f"{gpu_name} PyTorch FP16 GPU-preloaded timing (NOT directly comparable to L4 TensorRT 11.5 P95)",
        "arch": args.arch,
        "ckpt_path": args.ckpt,
        "locked_act_thr": args.act_thr,
        "params_total_m": round(tot_p, 3),
        "params_s2_m": round(tot_p - p2_p, 3),
        "params_p2_m": round(p2_p, 3),
        "eval_frames": len(eval_cached),
        "eval_sparse": sparse_m,
        "eval_dense": dense_m,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== FINAL INDEPENDENT EVAL CONFIRMATION ===", flush=True)
    print(f"GPU: {gpu_name} (PyTorch FP16) | arch={args.arch} | params={tot_p:.3f}M (S2={tot_p-p2_p:.3f}M)", flush=True)
    print(f"Checkpoint: {args.ckpt} | locked act_thr={args.act_thr:.2f}", flush=True)
    print(
        f"[Eval Sparse] SmRec(cls-agn)={sparse_m['small_recall']:.4f} ({sparse_m['small_tp']}/{sparse_m['small_total']}) "
        f"| SmRec(cls-aware)={sparse_m['small_recall_class_aware']:.4f} "
        f"| AP_small={sparse_m['AP_small']:.4f} | AP50={sparse_m['AP50']:.4f} | mAP={sparse_m['mAP50_95']:.4f} "
        f"| FP/f={sparse_m['fp_per_frame']:.3f} | MeanTiles={sparse_m['active_tiles_mean']:.2f} ({sparse_m['active_tile_pct']:.2f}%) "
        f"| A100 PyTorch P95={sparse_m['e2e_p95_ms']:.2f}ms (S2={sparse_m['s2_mean_ms']:.2f}ms)",
        flush=True,
    )
    print(
        f"[Eval Dense ] SmRec(cls-agn)={dense_m['small_recall']:.4f} ({dense_m['small_tp']}/{dense_m['small_total']}) "
        f"| AP_small={dense_m['AP_small']:.4f} | FP/f={dense_m['fp_per_frame']:.3f} | A100 PyTorch P95={dense_m['e2e_p95_ms']:.2f}ms",
        flush=True,
    )
    print(f"[Saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
