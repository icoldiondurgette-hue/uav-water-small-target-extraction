#!/usr/bin/env python3
"""
Two-Stage Student Continuation & Pretrained MobileNetV3-Small Distillation Trainer:
  - Stage 1: Continue original Exp2 LightS2StudentDetector from explicit --init-weights (S2_best.pth)
             with brand-new AdamW(lr=5e-5, wd=1e-2) + 6-epoch CosineAnnealingLR(eta_min=1e-6).
  - Stage 2: ImageNet-pretrained MobileNetV3-Small encoder + 1/4 FG/BG dual-branch + FarSeg++
             + Teacher-initialized P2DecoupledHead, differential LR (encoder 5e-5, other 2e-4),
             CosineAnnealingLR(T_max=24, eta_min=1e-6), regular S2 distillation (no S3 hard-tile weighting).
  - Strict Stopping Criteria on `calib` (413 frames, 2,310 small targets):
      1) Sparse small-target recall >= 64.31% (small_tp >= 1,486 / 2,310, class-agnostic IoU >= 0.50)
      2) Same checkpoint & same act_thr: fp_per_frame <= 4.26 (score_thresh=0.30, S4 ON, PosFB/Wakeup OFF)
    Threshold chosen strictly from Exp2 fixed 16-point grid; among qualifying thresholds, pick lowest active_tiles_mean.
  - Every epoch: log dense calib recall & save checkpoint to Drive.
  - Every 2 epochs AND final epoch: run full 16-point sparse calibration on calib; upon first pass,
    save checkpoint, reload from disk to re-verify once at locked act_thr, and stop immediately!
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from p2_block_detector import V0BaseClosedLoopDetector
from train_eval_exp1_closedloop import SeqDetDataset, collate_det, seed_everything
from student_model import LightS2StudentDetector
from mnv3_student import MobileNetV3SmallStudentDetector
from distill_losses import match_teacher_small_tiles_for_batch, compute_student_distill_loss
from train_student_exp2 import quick_eval_calib_dense
from eval_and_trt_exp2 import preload_split, run_eval_mode_pytorch

EXP2_DIR = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2_s2_distillation"
TEACHER_CKPT_DEFAULT = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights/exp1_v0base_seadronessee_fixed.pth"
OLD_S2_CKPT_DEFAULT = os.path.join(EXP2_DIR, "weights", "S2_best.pth")

EXP2_THR_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
TARGET_SMALL_TP = 1486
TARGET_SMALL_REC = 0.6431
TARGET_MAX_FP = 4.26


def build_student_for_stage(stage: int, num_classes: int, mid_dim: int = 64, pretrained: bool = True):
    if stage == 1:
        return LightS2StudentDetector(
            num_classes=num_classes, enc_channels=(24, 48, 96, 160), mid_dim=32, out_dim=64, head_dim=128, head_convs=4
        ), "dsconv"
    elif stage == 2:
        return MobileNetV3SmallStudentDetector(
            num_classes=num_classes, mid_dim=mid_dim, out_dim=64, head_dim=128, head_convs=4, pretrained=pretrained
        ), "mnv3_small"
    raise ValueError(f"Unsupported stage: {stage}")


@torch.no_grad()
def calibrate_sparse_on_calib(model, calib_cached, device, num_classes=5):
    """
    Sweep Exp2's exact 16-point act_thr grid on calib with score_thresh=0.30, S4 ON, PosFB OFF, Wakeup OFF.
    Returns dict with:
      - target_met (bool)
      - selected_thr, selected_metrics (if target_met, lowest active_tiles_mean among qualifying)
      - best_fp_compliant (best recall among thr with fp_per_frame <= 4.26, or None)
      - best_overall_recall (highest small_tp regardless of FP)
      - sweep (per-thr summary dict)
    """
    sweep = {}
    qualifying = []
    fp_compliant = []
    all_cands = []

    for thr in EXP2_THR_GRID:
        m, _, _, _ = run_eval_mode_pytorch(
            model, calib_cached, device, num_classes=num_classes,
            act_thresh=thr, force_dense=False, score_thresh=0.30, warmup=2,
        )
        m_rec = {
            "act_thr": round(thr, 2),
            "small_tp": int(m["small_tp"]),
            "small_total": int(m["small_total"]),
            "small_recall": float(m["small_recall"]),
            "small_recall_class_aware": float(m["small_recall_class_aware"]),
            "fp_per_frame": float(m["fp_per_frame"]),
            "f1": float(m["f1"]),
            "AP_small": float(m["AP_small"]),
            "AP50": float(m["AP50"]),
            "active_tiles_mean": float(m["active_tiles_mean"]),
            "active_tile_pct": float(m["active_tile_pct"]),
            "e2e_p95_ms_a100_pt": float(m["e2e_p95_ms"]),
        }
        sweep[f"{thr:.2f}"] = m_rec
        all_cands.append(m_rec)

        meets_rec = (m_rec["small_tp"] >= TARGET_SMALL_TP) and (m_rec["small_recall"] >= TARGET_SMALL_REC - 1e-9)
        meets_fp = (m_rec["fp_per_frame"] <= TARGET_MAX_FP + 1e-9)
        if meets_fp:
            fp_compliant.append(m_rec)
        if meets_rec and meets_fp:
            qualifying.append(m_rec)

    best_fp_comp = None
    if fp_compliant:
        # Highest small_tp, tie-break lowest active_tiles_mean, then highest thr
        fp_compliant.sort(key=lambda r: (-r["small_tp"], r["active_tiles_mean"], -r["act_thr"]))
        best_fp_comp = fp_compliant[0]

    all_cands.sort(key=lambda r: (-r["small_tp"], r["fp_per_frame"], r["active_tiles_mean"], -r["act_thr"]))
    best_overall = all_cands[0]

    if qualifying:
        # Lowest average active tiles, tie-break highest act_thr, then highest small_tp
        qualifying.sort(key=lambda r: (r["active_tiles_mean"], -r["act_thr"], -r["small_tp"]))
        sel = qualifying[0]
        return {
            "target_met": True,
            "n_qualifying_thrs": len(qualifying),
            "selected": sel,
            "best_fp_compliant": best_fp_comp,
            "best_overall_recall": best_overall,
            "sweep": sweep,
        }

    return {
        "target_met": False,
        "n_qualifying_thrs": 0,
        "selected": None,
        "best_fp_compliant": best_fp_comp,
        "best_overall_recall": best_overall,
        "sweep": sweep,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3")
    ap.add_argument("--manifest", default=os.path.join(EXP2_DIR, "split_manifest.json"))
    ap.add_argument("--teacher-ckpt", default=TEACHER_CKPT_DEFAULT)
    ap.add_argument("--init-weights", default=OLD_S2_CKPT_DEFAULT, help="Stage 1 explicit model-only weight init (NOT --resume)")
    ap.add_argument("--epochs", type=int, default=0, help="Default: 6 for stage 1, 24 for stage 2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5, help="Stage 1 LR (5e-5)")
    ap.add_argument("--enc-lr", type=float, default=5e-5, help="Stage 2 encoder LR (5e-5)")
    ap.add_argument("--other-lr", type=float, default=2e-4, help="Stage 2 non-encoder + P2 LR (2e-4)")
    ap.add_argument("--eta-min", type=float, default=1e-6)
    ap.add_argument("--mid-dim", type=int, default=64, help="Stage 2 internal FPN/FarSeg dim")
    ap.add_argument("--w-feat", type=float, default=0.25)
    ap.add_argument("--w-actkd", type=float, default=0.10)
    ap.add_argument("--w-keep", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-stage", action="store_true", help="Resume interrupted run of THIS same stage from its own last.pth")
    args = ap.parse_args()

    if args.epochs <= 0:
        args.epochs = 6 if args.stage == 1 else 24

    stage_tag = f"stage{args.stage}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.out_dir, "weights"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "results"), exist_ok=True)

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    num_classes = manifest["num_classes"]
    tr_recs = manifest["splits"]["train"]
    calib_recs = manifest["splits"]["calib"]

    train_ds = SeqDetDataset(tr_recs, img_size=(1024, 768), num_classes=num_classes, dataset_type="seadronessee", augment=True)
    calib_ds = SeqDetDataset(calib_recs, img_size=(1024, 768), num_classes=num_classes, dataset_type="seadronessee", augment=False)
    calib_cached = preload_split(calib_recs, num_classes, device)
    assert len(calib_cached) == 413, f"Expected 413 calib frames, got {len(calib_cached)}"

    # Load frozen Teacher T (v0_base)
    teacher = V0BaseClosedLoopDetector(
        num_classes=num_classes, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
    ).to(device)
    t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
    teacher.load_state_dict(t_ckpt["model"] if "model" in t_ckpt else t_ckpt, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Build Student
    seed_everything(args.seed)
    student, arch_name = build_student_for_stage(args.stage, num_classes=num_classes, mid_dim=args.mid_dim, pretrained=(args.stage == 2))
    student = student.to(device)

    init_desc = ""
    if args.stage == 1:
        # Explicit model-only weight loading from S2_best.pth (NEVER restore old optimizer/scheduler!)
        ck_init = torch.load(args.init_weights, map_location=device, weights_only=False)
        student.load_state_dict(ck_init["model"] if "model" in ck_init else ck_init, strict=True)
        init_desc = f"explicit_model_weights_only:{args.init_weights}"
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    else:
        # Stage 2: ImageNet pretrained MobileNetV3-Small + Teacher P2 head initialization
        student.p2_head.load_state_dict(teacher.p2_head.state_dict(), strict=True)
        init_desc = f"imagenet_pretrained:{student.encoder_name}+teacher_p2_head:{args.teacher_ckpt}"
        param_groups = student.get_param_groups(enc_lr=args.enc_lr, other_lr=args.other_lr, weight_decay=1e-2)
        opt = torch.optim.AdamW(param_groups)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tot_p = sum(p.numel() for p in student.parameters()) / 1e6
    p2_p = sum(p.numel() for p in student.p2_head.parameters()) / 1e6

    last_ckpt_path = os.path.join(args.out_dir, "weights", f"{stage_tag}_last.pth")
    best_dense_path = os.path.join(args.out_dir, "weights", f"{stage_tag}_best_dense.pth")
    closest_sparse_path = os.path.join(args.out_dir, "weights", f"{stage_tag}_closest_sparse.pth")
    log_json_path = os.path.join(args.out_dir, "logs", f"{stage_tag}_train_log.json")
    log_csv_path = os.path.join(args.out_dir, "logs", f"{stage_tag}_train_log.csv")
    calib_json_path = os.path.join(args.out_dir, "logs", f"{stage_tag}_sparse_calibs.json")
    summary_path = os.path.join(args.out_dir, "results", f"{stage_tag}_summary.json")

    start_epoch = 1
    history = []
    sparse_calibs = []
    best_dense_key = (-1.0, -1.0)
    best_closest_fp_rec = None     # dict(epoch, ckpt_path, metrics) for best FP<=4.26 recall
    best_closest_overall = None    # dict(epoch, ckpt_path, metrics) for overall highest recall

    if args.resume_stage and os.path.isfile(last_ckpt_path):
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        history = ck.get("history", [])
        sparse_calibs = ck.get("sparse_calibs", [])
        best_dense_key = tuple(ck.get("best_dense_key", (-1.0, -1.0)))
        best_closest_fp_rec = ck.get("best_closest_fp_rec", None)
        best_closest_overall = ck.get("best_closest_overall", None)
        print(f"[{stage_tag}] Resumed from epoch {start_epoch - 1}", flush=True)

    run_config = {
        "stage": args.stage,
        "arch": arch_name,
        "init_desc": init_desc,
        "params_total_m": round(tot_p, 3),
        "params_s2_m": round(tot_p - p2_p, 3),
        "params_p2_m": round(p2_p, 3),
        "enc_channels": list(getattr(student, "enc_channels", (24, 48, 96, 160))),
        "mid_dim": args.mid_dim if args.stage == 2 else 32,
        "distill_mode": "S2_uniform_no_hard_weight",
        "loss_weights": {"w_feat": args.w_feat, "w_actkd": args.w_actkd, "w_keep": args.w_keep},
        "optimizer": "AdamW",
        "weight_decay": 1e-2,
        "lrs": [pg["lr"] for pg in opt.param_groups],
        "param_group_names": [pg.get("name", "all") for pg in opt.param_groups],
        "scheduler": f"CosineAnnealingLR(T_max={args.epochs}, eta_min={args.eta_min})",
        "epochs": args.epochs,
        "img_size": [1024, 768],
        "effective_batch_size": args.batch_size * args.grad_accum,
        "fp16": True,
        "seed": args.seed,
        "stop_criteria": {
            "calib_sparse_small_tp_min": TARGET_SMALL_TP,
            "calib_sparse_small_recall_min": TARGET_SMALL_REC,
            "calib_sparse_fp_per_frame_max": TARGET_MAX_FP,
            "score_thresh": 0.30,
            "s4_on": True,
            "pos_fb": False,
            "wakeup": False,
            "thr_grid": EXP2_THR_GRID,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(os.path.join(args.out_dir, "logs", f"{stage_tag}_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    print(
        f"=== START {stage_tag.upper()} ({arch_name}, {tot_p:.3f}M / S2={tot_p-p2_p:.3f}M) | "
        f"epochs={args.epochs} bs={args.batch_size}x{args.grad_accum} lrs={run_config['lrs']} ===",
        flush=True,
    )

    target_reached_info = None

    for ep in range(start_epoch, args.epochs + 1):
        # Deterministic per-epoch seed (offset by stage so stage 1 & 2 remain reproducible)
        ep_seed = args.seed + ep * 1000
        seed_everything(ep_seed)
        g = torch.Generator()
        g.manual_seed(ep_seed)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=2, pin_memory=True, collate_fn=collate_det, drop_last=True, generator=g,
        )

        student.train()
        t_ep0 = time.perf_counter()
        sums = {"total": 0.0, "l_gt": 0.0, "l_feat": 0.0, "l_actkd": 0.0, "l_keep": 0.0}
        cnts = {"steps": 0, "n_pos_tiles": 0, "n_hard_tiles": 0}

        opt.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(train_loader, start=1):
            img = batch["image"].to(device, non_blocking=True)
            bt = {k: batch[k].to(device, non_blocking=True) for k in ["act_gt", "obj_gt", "reg_gt", "cls_gt", "pos_mask"]}

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                t_out = teacher(img, None)
            pos_tile_mask, _ = match_teacher_small_tiles_for_batch(
                t_out, batch["boxes"], batch["labels"], tile_size=32, stride=4, score_thresh=0.30, iou_thresh=0.50, small_area_px=1024.0
            )

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                s_out = student(img, None)
                loss, ld = compute_student_distill_loss(
                    s_out, bt, mode="S2", t_out=t_out, pos_tile_mask=pos_tile_mask,
                    tile_size=32, hard_prob_thresh=0.60, hard_weight=1.0,
                    w_feat=args.w_feat, w_actkd=args.w_actkd, w_keep=args.w_keep,
                )
                loss_scaled = loss / float(args.grad_accum)

            scaler.scale(loss_scaled).backward()
            if (step_i % args.grad_accum == 0) or (step_i == len(train_loader)):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            for k in sums:
                sums[k] += ld[k]
            cnts["n_pos_tiles"] += ld["n_pos_tiles"]
            cnts["n_hard_tiles"] += ld["n_hard_tiles"]
            cnts["steps"] += 1

        cur_lrs = [round(float(pg["lr"]), 8) for pg in opt.param_groups]
        sched.step()
        train_sec = time.perf_counter() - t_ep0

        # Per-epoch dense calib diagnostic
        t_ev0 = time.perf_counter()
        calib_dense = quick_eval_calib_dense(student, calib_ds, device, num_classes=num_classes, score_thresh=0.30)
        eval_sec = time.perf_counter() - t_ev0

        row = {
            "stage": args.stage,
            "epoch": ep,
            "lr_main": cur_lrs[0],
            "lr_other": cur_lrs[-1],
            "train_total": round(sums["total"] / max(cnts["steps"], 1), 4),
            "l_gt": round(sums["l_gt"] / max(cnts["steps"], 1), 4),
            "l_feat": round(sums["l_feat"] / max(cnts["steps"], 1), 4),
            "l_actkd": round(sums["l_actkd"] / max(cnts["steps"], 1), 4),
            "l_keep": round(sums["l_keep"] / max(cnts["steps"], 1), 4),
            "n_pos_tiles": cnts["n_pos_tiles"],
            "n_hard_tiles": cnts["n_hard_tiles"],
            **calib_dense,
            "train_sec": round(train_sec, 1),
            "eval_sec": round(eval_sec, 1),
        }
        history.append(row)

        cur_dense_key = (calib_dense["calib_small_recall"], calib_dense["calib_f1"])
        is_best_dense = cur_dense_key > best_dense_key
        if is_best_dense:
            best_dense_key = cur_dense_key
            torch.save({
                "stage": args.stage, "epoch": ep, "arch": arch_name,
                "model": student.state_dict(), "calib_dense": calib_dense, "config": run_config,
            }, best_dense_path)

        print(
            f"[{stage_tag}] Ep {ep:02d}/{args.epochs:02d} | lr={cur_lrs} | tot={row['train_total']:.4f} "
            f"(gt={row['l_gt']:.4f}, feat={row['l_feat']:.4f}, act={row['l_actkd']:.4f}, keep={row['l_keep']:.4f}) | "
            f"calib_dense SmRec={row['calib_small_recall']:.4f} FP/f={row['calib_fp_per_frame']:.3f} F1={row['calib_f1']:.4f} "
            f"{'*BEST_DENSE*' if is_best_dense else ''} | {train_sec:.1f}s+{eval_sec:.1f}s",
            flush=True,
        )

        # Every 2 epochs AND final epoch -> run full 16-threshold sparse calibration on calib
        do_sparse_calib = (ep % 2 == 0) or (ep == args.epochs)
        if do_sparse_calib:
            t_sc0 = time.perf_counter()
            cal = calibrate_sparse_on_calib(student, calib_cached, device, num_classes=num_classes)
            sc_sec = time.perf_counter() - t_sc0
            cal_entry = {"epoch": ep, "calib_sec": round(sc_sec, 1), **cal}
            sparse_calibs.append(cal_entry)

            bfp = cal["best_fp_compliant"]
            bov = cal["best_overall_recall"]
            bfp_str = (
                f"thr={bfp['act_thr']:.2f} SmRec={bfp['small_recall']:.4f} ({bfp['small_tp']}/2310) "
                f"FP/f={bfp['fp_per_frame']:.3f} Tiles={bfp['active_tiles_mean']:.2f}"
                if bfp else "NONE(all FP>4.26)"
            )
            print(
                f"  >>> [Sparse Calib Ep {ep:02d}] target_met={cal['target_met']} | "
                f"best(FP<=4.26): {bfp_str} | "
                f"best_overall: thr={bov['act_thr']:.2f} SmRec={bov['small_recall']:.4f} ({bov['small_tp']}/2310) FP/f={bov['fp_per_frame']:.3f} | {sc_sec:.1f}s",
                flush=True,
            )

            # Save per-calibrated-epoch checkpoint if it improves closest-to-target
            ep_ckpt_path = os.path.join(args.out_dir, "weights", f"{stage_tag}_ep{ep:02d}.pth")
            if bfp is not None:
                if (best_closest_fp_rec is None) or (
                    (bfp["small_tp"], -bfp["active_tiles_mean"]) > (best_closest_fp_rec["metrics"]["small_tp"], -best_closest_fp_rec["metrics"]["active_tiles_mean"])
                ):
                    torch.save({
                        "stage": args.stage, "epoch": ep, "arch": arch_name,
                        "model": student.state_dict(), "locked_act_thr": bfp["act_thr"],
                        "calib_sparse_metrics": bfp, "config": run_config,
                    }, closest_sparse_path)
                    best_closest_fp_rec = {"epoch": ep, "ckpt_path": closest_sparse_path, "metrics": bfp}

            if (best_closest_overall is None) or (bov["small_tp"] > best_closest_overall["metrics"]["small_tp"]):
                torch.save({
                    "stage": args.stage, "epoch": ep, "arch": arch_name,
                    "model": student.state_dict(), "locked_act_thr": bov["act_thr"],
                    "calib_sparse_metrics": bov, "config": run_config,
                }, ep_ckpt_path)
                best_closest_overall = {"epoch": ep, "ckpt_path": ep_ckpt_path, "metrics": bov}

            # Check if BOTH stopping criteria are met!
            if cal["target_met"]:
                sel = cal["selected"]
                locked_thr = sel["act_thr"]
                met_ckpt_path = os.path.join(args.out_dir, "weights", f"{stage_tag}_target_met_ep{ep:02d}.pth")
                torch.save({
                    "stage": args.stage, "epoch": ep, "arch": arch_name,
                    "model": student.state_dict(), "locked_act_thr": locked_thr,
                    "calib_sparse_metrics": sel, "config": run_config,
                }, met_ckpt_path)

                # Mandatory single re-verification by reloading saved checkpoint from disk!
                print(f"  *** TARGET MET at Ep {ep:02d} (thr={locked_thr:.2f})! Reloading {met_ckpt_path} to re-verify on calib... ***", flush=True)
                recheck_mod, _ = build_student_for_stage(args.stage, num_classes=num_classes, mid_dim=args.mid_dim, pretrained=False)
                recheck_mod = recheck_mod.to(device)
                re_ck = torch.load(met_ckpt_path, map_location=device, weights_only=False)
                recheck_mod.load_state_dict(re_ck["model"], strict=True)
                recheck_mod.eval()
                re_m, _, _, _ = run_eval_mode_pytorch(
                    recheck_mod, calib_cached, device, num_classes=num_classes,
                    act_thresh=locked_thr, force_dense=False, score_thresh=0.30, warmup=5,
                )
                re_ok = (re_m["small_tp"] >= TARGET_SMALL_TP) and (re_m["small_recall"] >= TARGET_SMALL_REC - 1e-9) and (re_m["fp_per_frame"] <= TARGET_MAX_FP + 1e-9)
                print(
                    f"  *** RE-VERIFY RESULT: ok={re_ok} | SmRec={re_m['small_recall']:.4f} ({re_m['small_tp']}/{re_m['small_total']}) "
                    f"| FP/f={re_m['fp_per_frame']:.3f} | Tiles={re_m['active_tiles_mean']:.2f} ***",
                    flush=True,
                )
                del recheck_mod
                if re_ok:
                    target_reached_info = {
                        "epoch": ep,
                        "ckpt_path": met_ckpt_path,
                        "locked_act_thr": locked_thr,
                        "calib_initial": sel,
                        "calib_reverified": re_m,
                    }

        # Always save full resumable checkpoint & logs to Drive every epoch
        torch.save({
            "stage": args.stage,
            "epoch": ep,
            "arch": arch_name,
            "model": student.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "sparse_calibs": sparse_calibs,
            "best_dense_key": list(best_dense_key),
            "best_closest_fp_rec": best_closest_fp_rec,
            "best_closest_overall": best_closest_overall,
            "config": run_config,
        }, last_ckpt_path)

        with open(log_json_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        with open(calib_json_path, "w", encoding="utf-8") as f:
            json.dump(sparse_calibs, f, indent=2, ensure_ascii=False)

        if target_reached_info is not None:
            print(f"=== EARLY STOP {stage_tag.upper()}: TARGET MET & RE-VERIFIED AT EPOCH {ep:02d}! ===", flush=True)
            break

    summary = {
        "stage": args.stage,
        "arch": arch_name,
        "target_met": target_reached_info is not None,
        "target_reached_info": target_reached_info,
        "best_closest_fp_compliant": best_closest_fp_rec,
        "best_closest_overall_recall": best_closest_overall,
        "best_dense_ckpt": best_dense_path,
        "last_ckpt": last_ckpt_path,
        "epochs_completed": len(history),
        "config": run_config,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"=== {stage_tag.upper()} SUMMARY SAVED -> {summary_path} (target_met={summary['target_met']}) ===", flush=True)


if __name__ == "__main__":
    main()
