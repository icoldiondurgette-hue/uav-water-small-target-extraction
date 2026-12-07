#!/usr/bin/env python3
"""
Unified training, evaluation, patent-metric benchmarking, and ONNX export script
for Module 1 3-Group Controlled Ablation:
  - Exp-1: v0_base     (SegFormer-B0 + UNet-skip + FarSeg++ + WaSR + M_act)
  - Exp-2: v1_freq     (Replace ONLY P2 1/4 shallow-deep fusion with official FreqFusion, TPAMI 2024)
  - Exp-3: v2_lrformer (Replace ONLY shared encoder with official LRFormer-T, TPAMI 2025)

Supports:
  - Stage A: LaRS v1.0.0 (6-class panoptic + Buoy/Other & SmallDyn IoU + M_act coverage)
  - Stage B: WaterScenes (RGB + 5-ch structured 4D Radar M_geo=[h,v,power,V_valid,P_conf], with --use-radar toggle)
"""
import argparse
import json
import os
import random
import sys
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from datasets_m1 import (
    LaRS6ClassDataset,
    WaterScenesM1Dataset,
    ensure_lars_unpacked,
    ensure_waterscenes_unpacked,
)
from metrics_m1 import (
    LARS_6CLASS_NAMES,
    MultiClassConfusion,
    benchmark_gpu_latency,
    compute_binary_metrics,
    compute_fixed_fpr_recall,
    evaluate_active_mask_sample,
    make_active_mask,
)
from models_m1 import build_m1_model, compute_m1_loss


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def denorm_rgb(t: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    arr = t.detach().cpu().numpy() * std + mean
    arr = np.clip(arr.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return arr


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    stage: str,
    num_classes: int,
    use_radar: bool,
    device: torch.device,
    act_thresh: float = 0.15,
    dilate_px: int = 9,
    save_preview_path: str = None,
):
    model.eval()
    conf = MultiClassConfusion(num_classes=num_classes, ignore_index=255)
    rows = []

    sweep_thresholds = [0.10, 0.15, 0.20, 0.30]
    sweep_stats = {
        thr: {
            "active_area": [],
            "fg_hit": 0, "fg_tot": 0,
            "sm_hit": 0, "sm_tot": 0,
            "inst_total": 0, "inst_hit1": 0, "inst_hit50": 0,
        }
        for thr in sweep_thresholds
    }

    bg_score_chunks = []
    small_score_chunks = []
    weak_score_chunks = []
    preview_samples = []

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        radar5 = batch["radar5"].to(device, non_blocking=True)
        if not use_radar:
            radar5 = torch.zeros_like(radar5)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(img, radar5)
        logits = out["seg_logits"]  # [B, C, H, W]
        act_prob = torch.sigmoid(out["act_logits"])[:, 0]  # [B, H, W]

        preds = logits.argmax(dim=1).cpu().numpy()
        act_np = act_prob.float().cpu().numpy()
        masks_np = batch["mask"].numpy()
        fg_np = batch["fg"].numpy()
        small_np = batch["small_fg"].numpy()
        valid_np = batch["valid"].numpy()
        weak_np = batch["weak_echo"].numpy()
        stems = batch["stem"]

        for i in range(len(stems)):
            pred_i = preds[i]
            gt_i = masks_np[i]
            fg_i = (fg_np[i] > 0.5).astype(np.uint8)
            sm_i = (small_np[i] > 0.5).astype(np.uint8)
            val_i = (valid_np[i] > 0.5).astype(np.uint8)
            wk_i = (weak_np[i] > 0.5).astype(np.uint8)
            ap_i = act_np[i]

            conf.update(pred_i, gt_i)

            # Binary foreground obstacle mask from prediction
            if stage == "lars":
                pred_fg = np.isin(pred_i, [2, 3, 4, 5]).astype(np.uint8)
                pred_fg[val_i == 0] = 0
                gt_fg = fg_i.copy()
                gt_fg[val_i == 0] = 0
            else:
                pred_fg = (pred_i == 1).astype(np.uint8)
                gt_fg = fg_i.copy()

            iou, dice, xor, hd = compute_binary_metrics(pred_fg, gt_fg)

            # Sweep M_act metrics
            main_act = None
            for thr in sweep_thresholds:
                st = evaluate_active_mask_sample(
                    ap_i, fg_i, sm_i, val_i, thresh=thr, dilate_px=dilate_px
                )
                d = sweep_stats[thr]
                d["active_area"].append(st["active_area_ratio"])
                d["fg_hit"] += st["fg_hit"]
                d["fg_tot"] += st["fg_tot"]
                d["sm_hit"] += st["sm_hit"]
                d["sm_tot"] += st["sm_tot"]
                d["inst_total"] += st["inst_total"]
                d["inst_hit1"] += st["inst_hit1"]
                d["inst_hit50"] += st["inst_hit50"]
                if abs(thr - act_thresh) < 1e-6:
                    main_act = st

            rows.append({
                "stem": stems[i],
                "iou": iou,
                "dice": dice,
                "xor": xor,
                "hd": hd,
                "active_area": main_act["active_area_ratio"],
                "small_inst_total": main_act["inst_total"],
                "small_inst_hit50": main_act["inst_hit50"],
            })

            # Subsample scores for fixed-FPR recall calculation (memory bounded)
            bg_mask = (fg_i == 0) & (val_i > 0)
            if bg_mask.any():
                b_sc = ap_i[bg_mask]
                if b_sc.size > 4096:
                    b_sc = b_sc[np.linspace(0, b_sc.size - 1, 4096, dtype=int)]
                bg_score_chunks.append(b_sc)
            if (sm_i > 0).any():
                small_score_chunks.append(ap_i[sm_i > 0])
            if (wk_i > 0).any():
                weak_score_chunks.append(ap_i[wk_i > 0])

            if save_preview_path and len(preview_samples) < 4:
                preview_samples.append((
                    denorm_rgb(batch["image"][i]),
                    gt_fg,
                    pred_fg,
                    make_active_mask(ap_i, thresh=act_thresh, dilate_px=dilate_px),
                    stems[i],
                    iou,
                ))

    df = pd.DataFrame(rows)
    mc = conf.compute()

    bg_all = np.concatenate(bg_score_chunks) if bg_score_chunks else np.array([], dtype=np.float32)
    sm_all = np.concatenate(small_score_chunks) if small_score_chunks else np.array([], dtype=np.float32)
    wk_all = np.concatenate(weak_score_chunks) if weak_score_chunks else np.array([], dtype=np.float32)

    small_fpr = compute_fixed_fpr_recall(bg_all, sm_all)
    weak_fpr = compute_fixed_fpr_recall(bg_all, wk_all)

    sweep_summary = {}
    for thr, d in sweep_stats.items():
        sweep_summary[f"thr_{thr:.2f}"] = {
            "active_area_ratio": float(np.mean(d["active_area"])) if d["active_area"] else 0.0,
            "fg_pixel_recall": float(d["fg_hit"] / max(d["fg_tot"], 1)),
            "small_pixel_recall": float(d["sm_hit"] / max(d["sm_tot"], 1)),
            "small_inst_total": int(d["inst_total"]),
            "small_inst_hit1_rate": float(d["inst_hit1"] / max(d["inst_total"], 1)),
            "small_inst_hit50_rate": float(d["inst_hit50"] / max(d["inst_total"], 1)),
        }

    summary = {
        "n_val": len(df),
        "bin_miou": float(df["iou"].mean()),
        "bin_dice": float(df["dice"].mean()),
        "bin_xor": float(df["xor"].mean()),
        "bin_hd": float(df["hd"].mean()),
        "global_miou": mc["global_miou"],
        "pixel_acc": mc["pixel_acc"],
        "per_class_iou": (
            {LARS_6CLASS_NAMES[k]: mc["per_class_iou"][k] for k in range(len(LARS_6CLASS_NAMES))}
            if stage == "lars"
            else {"Water/BG": mc["per_class_iou"][0], "Obstacle": mc["per_class_iou"][1]}
        ),
        "active_mask_sweep": sweep_summary,
        "small_target_fixed_fpr": small_fpr,
        "weak_echo_fixed_fpr": weak_fpr,
    }

    if save_preview_path and preview_samples:
        fig, axes = plt.subplots(len(preview_samples), 4, figsize=(14, 3.2 * len(preview_samples)))
        if len(preview_samples) == 1:
            axes = axes[None, :]
        for r, (rgb, gtf, prf, mact, stem, iou) in enumerate(preview_samples):
            axes[r, 0].imshow(rgb); axes[r, 0].set_title(f"{stem} (RGB)"); axes[r, 0].axis("off")
            axes[r, 1].imshow(gtf, cmap="gray"); axes[r, 1].set_title("GT FG"); axes[r, 1].axis("off")
            axes[r, 2].imshow(prf, cmap="gray"); axes[r, 2].set_title(f"Pred FG (IoU={iou:.3f})"); axes[r, 2].axis("off")
            ov = rgb.copy()
            ov[mact > 0] = (0.55 * ov[mact > 0] + 0.45 * np.array([255, 60, 40])).astype(np.uint8)
            axes[r, 3].imshow(ov); axes[r, 3].set_title(f"M_act (area={mact.mean()*100:.1f}%)"); axes[r, 3].axis("off")
        plt.tight_layout()
        plt.savefig(save_preview_path, dpi=140)
        plt.close(fig)

    return summary, df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["lars", "waterscenes"], required=True)
    parser.add_argument("--variant", choices=["v0_base", "v1_freq", "v2_lrformer"], required=True)
    parser.add_argument("--use-radar", action="store_true", help="Enable 5-ch structured 4D radar prior gating (Stage B)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--img-w", type=int, default=512)
    parser.add_argument("--img-h", type=int, default=384)
    parser.add_argument("--act-thresh", type=float, default=0.15)
    parser.add_argument("--dilate-px", type=int, default=9)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--out-dir", default=SCRIPT_DIR)
    parser.add_argument("--lars-root", default="/content/data/lars")
    parser.add_argument("--ws-root", default="/content/data/waterscenes_samples")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(os.path.join(args.out_dir, "weights"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "results"), exist_ok=True)

    tag = f"{args.variant}_{args.stage}"
    if args.stage == "waterscenes":
        tag += "_radar" if args.use_radar else "_rgb"
    if args.smoke_test:
        tag += "_smoke"

    img_size = (args.img_w, args.img_h)
    max_tr = 24 if args.smoke_test else None
    max_va = 10 if args.smoke_test else None
    epochs = 1 if args.smoke_test else args.epochs
    bs = min(args.batch_size, 8) if args.smoke_test else args.batch_size

    if args.stage == "lars":
        lars_dir = ensure_lars_unpacked(args.lars_root)
        train_ds = LaRS6ClassDataset(lars_dir, split="train", img_size=img_size, augment=True, max_samples=max_tr)
        val_ds = LaRS6ClassDataset(lars_dir, split="val", img_size=img_size, augment=False, max_samples=max_va)
        num_classes = 6
        use_radar = False
    else:
        ws_dir = ensure_waterscenes_unpacked(args.ws_root)
        train_ds = WaterScenesM1Dataset(ws_dir, split="train", img_size=img_size, augment=True, max_samples=max_tr)
        val_ds = WaterScenesM1Dataset(ws_dir, split="val", img_size=img_size, augment=False, max_samples=max_va)
        num_classes = 2
        use_radar = bool(args.use_radar)

    print(
        f"=== [{tag}] device={device} | train={len(train_ds)} | val={len(val_ds)} "
        f"| epochs={epochs} | bs={bs} | use_radar={use_radar} ===",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=(len(train_ds) >= bs)
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, min(bs, 8)), shuffle=False, num_workers=2, pin_memory=True
    )

    model = build_m1_model(
        variant=args.variant,
        num_classes=num_classes,
        use_radar_gate=use_radar,
        pretrained=True,
    ).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{tag}] Model params: {params_m:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_summary = None
    best_df = None
    best_epoch = 0
    wpath = os.path.join(args.out_dir, "weights", f"{tag}_best.pth")
    cpath = os.path.join(args.out_dir, "results", f"{tag}_val_scores.csv")
    jpath = os.path.join(args.out_dir, "results", f"{tag}_summary.json")
    ppath = os.path.join(args.out_dir, "results", f"{tag}_preview.png")

    t_train0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_steps = 0
        for batch in tqdm(train_loader, desc=f"[{tag}] Ep {ep}/{epochs}", leave=False):
            img = batch["image"].to(device, non_blocking=True)
            radar5 = batch["radar5"].to(device, non_blocking=True)
            if not use_radar:
                radar5 = torch.zeros_like(radar5)
            mask = batch["mask"].to(device, non_blocking=True)
            fg = batch["fg"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(img, radar5)
                loss, _ = compute_m1_loss(out, mask, fg, valid, stage=args.stage)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        val_summary, val_df = evaluate_model(
            model, val_loader, args.stage, num_classes, use_radar, device,
            act_thresh=args.act_thresh, dilate_px=args.dilate_px,
        )
        key_metric = val_summary["global_miou"] if args.stage == "lars" else val_summary["bin_miou"]
        mact_015 = val_summary["active_mask_sweep"][f"thr_{args.act_thresh:.2f}"]
        extra = ""
        if args.stage == "lars":
            extra = (
                f" | Buoy={val_summary['per_class_iou']['Buoy/Other']:.4f}"
                f" SmallDyn={val_summary['per_class_iou']['SmallDyn']:.4f}"
            )
        print(
            f"[{tag}] Ep {ep:02d}/{epochs:02d} | loss={running_loss/max(n_steps,1):.4f} "
            f"| bin_mIoU={val_summary['bin_miou']:.4f} | glob_mIoU={val_summary['global_miou']:.4f}{extra} "
            f"| M_act(area={mact_015['active_area_ratio']*100:.1f}%, sm_inst50={mact_015['small_inst_hit50_rate']*100:.1f}%)",
            flush=True,
        )
        if key_metric > best_score:
            best_score = key_metric
            best_epoch = ep
            best_summary = val_summary
            best_df = val_df
            torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(args)}, wpath)

    train_secs = time.perf_counter() - t_train0

    # Reload best weights for final preview + latency + ONNX export
    ckpt = torch.load(wpath, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    best_summary, best_df = evaluate_model(
        model, val_loader, args.stage, num_classes, use_radar, device,
        act_thresh=args.act_thresh, dilate_px=args.dilate_px, save_preview_path=ppath,
    )

    dummy_img = torch.randn(1, 3, args.img_h, args.img_w, device=device)
    dummy_rad = torch.randn(1, 5, args.img_h, args.img_w, device=device) if use_radar else torch.zeros(1, 5, args.img_h, args.img_w, device=device)
    lat = benchmark_gpu_latency(model, (dummy_img, dummy_rad), warmup=30, iters=150, use_fp16=True)

    best_summary["tag"] = tag
    best_summary["variant"] = args.variant
    best_summary["stage"] = args.stage
    best_summary["use_radar"] = use_radar
    best_summary["params_M"] = round(params_m, 3)
    best_summary["best_epoch"] = best_epoch
    best_summary["epochs"] = epochs
    best_summary["train_secs"] = round(train_secs, 1)
    best_summary["gpu_name"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    best_summary["latency_fp16"] = lat

    best_df.to_csv(cpath, index=False)
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(best_summary, f, indent=2, ensure_ascii=False)

    if args.export_onnx:
        onnx_path = os.path.join(args.out_dir, "weights", f"{tag}.onnx")
        class _ExportWrapper(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, x, r):
                o = self.m(x, r)
                return o["seg_logits"], o["act_logits"], o["F_fg"], o["F_bg"]
        try:
            model.eval()
            torch.onnx.export(
                _ExportWrapper(model),
                (dummy_img, dummy_rad),
                onnx_path,
                input_names=["image", "radar5"],
                output_names=["seg_logits", "act_logits", "F_fg", "F_bg"],
                opset_version=17,
            )
            best_summary["onnx_path"] = onnx_path
            print(f"[{tag}] Exported ONNX -> {onnx_path}", flush=True)
        except Exception as e:
            print(f"[{tag}] ONNX export warning: {e}", flush=True)

    print(
        f"=== DONE [{tag}] BestEp={best_epoch}/{epochs} | Params={params_m:.2f}M "
        f"| bin_mIoU={best_summary['bin_miou']:.4f} | glob_mIoU={best_summary['global_miou']:.4f} "
        f"| FP16 mean={lat['mean_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms ({lat['fps']:.1f} FPS) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
