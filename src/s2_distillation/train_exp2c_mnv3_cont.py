#!/usr/bin/env python3
"""
Exp2c: Seamless Continuation of Pretrained MobileNetV3-Small Full-8930 Distillation (Ep 04 -> Ep 08).

Design & Strict Discipline:
  1. Keeps ALL prior Exp2b (`exp2b_s2_cont_and_mnv3/`) artifacts 100% READ-ONLY.
  2. Resumes seamlessly from `stage2_full_ckpt_ep03.pth` (epoch=3, global_step=3,348) with exact
     model, AdamW optimizer, CosineAnnealingLR(T_max=11160), GradScaler, and RNG states.
  3. Runs Ep 04..max_epoch (default 8 = 5 additional full epochs, +5,580 steps) WITHOUT early-stopping
     at the 64.31% threshold, to test how much closer the 2.213M student can approach Teacher v0_base
     (calib 64.76%-64.81%, eval 74.86%) while keeping FP/f <= 4.26.
  4. Strict `calib`-only selection (eval is NEVER touched during training):
       - Every epoch evaluates calib dense + full 16-point sparse grid [0.10..0.85].
       - Saves `exp2c_best_fp_compliant.pth` whenever a new best calib small_tp at FP/f <= 4.26 is achieved
         (tie-break: lower fp_per_frame, then fewer active_tiles_mean).
       - Also saves `exp2c_best_strict_fp396.pth` (best calib small_tp at FP/f <= 3.96, matching Ep03 FP).
       - Early plateau guard: stops if 3 consecutive epochs fail to improve calib best FP-compliant recall.
  5. Writes verified resumable full checkpoints every epoch (keeping latest 2) and logs JSON/CSV to `--out-dir`.
  6. After training finishes, runs ONE single untouched `eval` (412 frames / 2,303 small GT) confirmation
     on the locked winning checkpoint (both Sparse & Dense + exact per-GT box overlap parity audit).
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP2_DRIVE_CODE = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2_s2_distillation/code"
for d in (SCRIPT_DIR, EXP2_DRIVE_CODE):
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)

from p2_block_detector import V0BaseClosedLoopDetector
from train_eval_exp1_closedloop import SeqDetDataset, collate_det, seed_everything
from mnv3_student import MobileNetV3SmallStudentDetector
from distill_losses import match_teacher_small_tiles_for_batch, compute_student_distill_loss
from train_student_exp2 import quick_eval_calib_dense
from eval_and_trt_exp2 import preload_split, run_eval_mode_pytorch
from run_exp2b_train import (
    EXP2_THR_GRID,
    TARGET_MAX_FP,
    TEACHER_CKPT_DEFAULT,
    calibrate_sparse_on_calib,
)
from export_and_bench_mnv3_trt import compute_box_parity, _strip_eval_arrays
from eval_metrics import evaluate_detection_detailed


EP03_CALIB_REF = {
    "epoch": 3,
    "global_step": 3348,
    "act_thr": 0.85,
    "small_tp": 1497,
    "small_recall": 0.6481,
    "fp_per_frame": 3.959,
    "active_tiles_mean": 5.94,
}


def save_verified_full_checkpoint(state: dict, ckpt_path: str, keep_paths_list: list, keep_n: int = 2):
    tmp_path = ckpt_path + ".tmp"
    torch.save(state, tmp_path)
    chk = torch.load(tmp_path, map_location="cpu", weights_only=False)
    for req_k in ["model", "optimizer", "scheduler", "scaler", "py_rng", "np_rng", "torch_rng", "epoch", "global_step"]:
        assert req_k in chk, f"Checkpoint verification failed: missing key {req_k}"
    del chk
    os.replace(tmp_path, ckpt_path)
    print(f"  [CKPT VERIFIED] {os.path.basename(ckpt_path)} (ep={state['epoch']}, step={state['global_step']})", flush=True)

    if ckpt_path not in keep_paths_list:
        keep_paths_list.append(ckpt_path)
    while len(keep_paths_list) > keep_n:
        old_p = keep_paths_list.pop(0)
        if os.path.isfile(old_p) and old_p != ckpt_path:
            try:
                os.remove(old_p)
                print(f"  [CKPT PRUNED] Removed old full ckpt {os.path.basename(old_p)}", flush=True)
            except OSError as e:
                print(f"  [CKPT WARN] Failed to remove {old_p}: {e}", flush=True)


def run_eval_with_parity(model, eval_cached, device, num_classes: int, act_thresh: float):
    """Run both Sparse and Dense on untouched eval and compute exact per-GT box overlap parity."""
    m_sp, _, preds_sp, _ = run_eval_mode_pytorch(
        model, eval_cached, device, num_classes=num_classes,
        act_thresh=act_thresh, force_dense=False, score_thresh=0.30, warmup=10,
    )
    m_dn, _, preds_dn, _ = run_eval_mode_pytorch(
        model, eval_cached, device, num_classes=num_classes,
        act_thresh=act_thresh, force_dense=True, score_thresh=0.30, warmup=10,
    )
    ev_dn = evaluate_detection_detailed(eval_cached, preds_dn, num_classes=num_classes)
    ev_sp = evaluate_detection_detailed(eval_cached, preds_sp, num_classes=num_classes)
    parity = compute_box_parity(ev_dn, ev_sp)
    return m_sp, m_dn, parity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--resume-from",
        default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3/weights/stage2_full_ckpt_ep03.pth",
    )
    ap.add_argument(
        "--out-dir",
        default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2c_mnv3_full8930_cont",
    )
    ap.add_argument(
        "--manifest",
        default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3/split_manifest_full8930.json",
    )
    ap.add_argument("--teacher-ckpt", default=TEACHER_CKPT_DEFAULT)
    ap.add_argument("--max-epochs", type=int, default=8, help="Continue Ep 04..08 (total 8 epochs out of 10 planned)")
    ap.add_argument("--planned-total-epochs", type=int, default=10, help="Must match original CosineAnnealingLR T_max=10 epochs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--enc-lr", type=float, default=5e-5)
    ap.add_argument("--other-lr", type=float, default=2e-4)
    ap.add_argument("--eta-min", type=float, default=1e-6)
    ap.add_argument("--mid-dim", type=int, default=64)
    ap.add_argument("--w-feat", type=float, default=0.25)
    ap.add_argument("--w-actkd", type=float, default=0.10)
    ap.add_argument("--w-keep", type=float, default=0.25)
    ap.add_argument("--plateau-patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = os.path.join(args.out_dir, "weights")
    logs_dir = os.path.join(args.out_dir, "logs")
    results_dir = os.path.join(args.out_dir, "results")
    for d in (weights_dir, logs_dir, results_dir):
        os.makedirs(d, exist_ok=True)

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    num_classes = int(manifest["num_classes"])
    tr_recs = manifest["splits"]["train"]
    calib_recs = manifest["splits"]["calib"]
    eval_recs = manifest["splits"]["eval"]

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

    # Build Student and resume cleanly from Ep 03 (or latest exp2c ckpt if restarting)
    student = MobileNetV3SmallStudentDetector(
        num_classes=num_classes, mid_dim=args.mid_dim, out_dim=64, head_dim=128, head_convs=4, pretrained=False
    ).to(device)
    opt = torch.optim.AdamW(student.get_param_groups(enc_lr=args.enc_lr, other_lr=args.other_lr, weight_decay=1e-2))
    steps_per_epoch = len(train_ds) // args.batch_size
    total_planned_steps = steps_per_epoch * args.planned_total_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_planned_steps, eta_min=args.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Check if an existing exp2c full checkpoint is newer than resume-from
    existing_exp2c = sorted(glob.glob(os.path.join(weights_dir, "exp2c_ckpt_ep*.pth")), reverse=True)
    ckpt_to_load = existing_exp2c[0] if existing_exp2c else args.resume_from
    ck = torch.load(ckpt_to_load, map_location="cpu", weights_only=False)
    student.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(ck["optimizer"])
    sched.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"])
    start_epoch = int(ck["epoch"]) + 1
    global_step = int(ck["global_step"])
    history = list(ck.get("history", []))
    sparse_calibs = list(ck.get("sparse_calibs", []))
    kept_full_ckpts = [p for p in ck.get("kept_full_ckpts", []) if os.path.isfile(p) and p.startswith(weights_dir)]
    if "py_rng" in ck:
        random.setstate(ck["py_rng"])
    if "np_rng" in ck:
        np.random.set_state(ck["np_rng"])
    if "torch_rng" in ck:
        torch.set_rng_state(ck["torch_rng"].cpu())
    if "cuda_rng" in ck and ck["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])

    print(
        f"=== EXP2C CONTINUATION: Resumed from {ckpt_to_load} (ep={start_epoch-1}, global_step={global_step}) -> Ep {start_epoch:02d}..{args.max_epochs:02d} ===",
        flush=True,
    )
    print(f"    Baseline to beat (Ep03 calib): SmRec={EP03_CALIB_REF['small_recall']:.4f} ({EP03_CALIB_REF['small_tp']}/2310) | FP/f={EP03_CALIB_REF['fp_per_frame']:.3f} | thr={EP03_CALIB_REF['act_thr']}", flush=True)

    best_fp_comp_path = os.path.join(weights_dir, "exp2c_best_fp_compliant.pth")
    best_strict_fp_path = os.path.join(weights_dir, "exp2c_best_strict_fp396.pth")
    best_overall_path = os.path.join(weights_dir, "exp2c_best_overall.pth")
    best_dense_path = os.path.join(weights_dir, "exp2c_best_dense.pth")
    log_json_path = os.path.join(logs_dir, "exp2c_train_log.json")
    log_csv_path = os.path.join(logs_dir, "exp2c_train_log.csv")
    calib_json_path = os.path.join(logs_dir, "exp2c_sparse_calibs.json")

    best_fp_comp = ck.get("exp2c_best_fp_comp", None)
    best_strict_fp = ck.get("exp2c_best_strict_fp", None)
    best_overall = ck.get("exp2c_best_overall", None)
    best_dense_key = tuple(ck.get("best_dense_key", (-1.0, -1.0)))
    # Track improvement relative to Ep03 baseline (1497 TP @ FP<=4.26)
    best_tp_track = best_fp_comp["metrics"]["small_tp"] if best_fp_comp else EP03_CALIB_REF["small_tp"]
    no_improve_count = 0

    for ep in range(start_epoch, args.max_epochs + 1):
        ep_seed = args.seed + 20000 + ep * 1000
        seed_everything(ep_seed)
        g = torch.Generator()
        g.manual_seed(ep_seed)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, collate_fn=collate_det, drop_last=True, generator=g,
        )

        student.train()
        t_ep0 = time.perf_counter()
        sums = {"total": 0.0, "l_gt": 0.0, "l_feat": 0.0, "l_actkd": 0.0, "l_keep": 0.0}
        cnts = {"steps": 0, "n_pos_tiles": 0, "n_hard_tiles": 0}

        opt.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(train_loader, start=1):
            img = batch["image"].to(device, non_blocking=True)
            bt = {k: batch[k].to(device, non_blocking=True) for k in ["act_gt", "obj_gt", "reg_gt", "cls_gt", "pos_mask"]}

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                t_out = teacher(img, None)
            pos_tile_mask, _ = match_teacher_small_tiles_for_batch(
                t_out, batch["boxes"], batch["labels"], tile_size=32, stride=4, score_thresh=0.30, iou_thresh=0.50, small_area_px=1024.0
            )

            with torch.amp.autocast("cuda", dtype=torch.float16):
                s_out = student(img, None)
                loss, ld = compute_student_distill_loss(
                    s_out, bt, mode="S2", t_out=t_out, pos_tile_mask=pos_tile_mask,
                    tile_size=32, hard_prob_thresh=0.60, hard_weight=1.0,
                    w_feat=args.w_feat, w_actkd=args.w_actkd, w_keep=args.w_keep,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            global_step += 1

            for k in sums:
                sums[k] += ld[k]
            cnts["n_pos_tiles"] += ld["n_pos_tiles"]
            cnts["n_hard_tiles"] += ld["n_hard_tiles"]
            cnts["steps"] += 1

            if step_i % 250 == 0 or step_i == len(train_loader):
                elap = time.perf_counter() - t_ep0
                cur_lrs = [round(float(pg["lr"]), 8) for pg in opt.param_groups]
                print(
                    f"  [exp2c] Ep {ep:02d} step {step_i:4d}/{len(train_loader)} (global={global_step}) | "
                    f"avg_tot={sums['total']/cnts['steps']:.4f} (gt={sums['l_gt']/cnts['steps']:.4f}) | lrs={cur_lrs} | {elap:.0f}s",
                    flush=True,
                )

        train_sec = time.perf_counter() - t_ep0
        cur_lrs = [round(float(pg["lr"]), 8) for pg in opt.param_groups]

        # Dense calib eval
        t_ev0 = time.perf_counter()
        calib_dense = quick_eval_calib_dense(student, calib_ds, device, num_classes=num_classes, score_thresh=0.30)
        eval_sec = time.perf_counter() - t_ev0
        row = {
            "stage": "exp2c_cont",
            "epoch": ep,
            "global_step": global_step,
            "lr_enc": cur_lrs[0],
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
            torch.save({"epoch": ep, "global_step": global_step, "arch": "mnv3_small", "model": student.state_dict(), "calib_dense": calib_dense}, best_dense_path)

        print(
            f"[exp2c] Ep {ep:02d}/{args.max_epochs:02d} (step={global_step}) | tot={row['train_total']:.4f} | "
            f"calib_dense SmRec={row['calib_small_recall']:.4f} FP/f={row['calib_fp_per_frame']:.3f} F1={row['calib_f1']:.4f} "
            f"{'*BEST_DENSE*' if is_best_dense else ''} | {train_sec:.1f}s+{eval_sec:.1f}s",
            flush=True,
        )

        # Full 16-point sparse calib sweep
        t_sc0 = time.perf_counter()
        cal = calibrate_sparse_on_calib(student, calib_cached, device, num_classes=num_classes)
        sc_sec = time.perf_counter() - t_sc0
        cal_entry = {"tag": f"ep{ep:02d}", "epoch": ep, "global_step": global_step, "calib_sec": round(sc_sec, 1), **cal}
        sparse_calibs.append(cal_entry)

        bfp = cal["best_fp_compliant"]
        bov = cal["best_overall_recall"]
        # Also pick strict FP<=3.96 (matching Ep03 FP)
        strict_cands = [r for r in cal["sweep"].values() if r["fp_per_frame"] <= 3.96]
        strict_cands.sort(key=lambda r: (-r["small_tp"], r["active_tiles_mean"], -r["act_thr"]))
        bstrict = strict_cands[0] if strict_cands else None

        bfp_s = (
            f"thr={bfp['act_thr']:.2f} SmRec={bfp['small_recall']:.4f} ({bfp['small_tp']}/2310) FP/f={bfp['fp_per_frame']:.3f} AP_s={bfp['AP_small']:.4f} Tiles={bfp['active_tiles_mean']:.2f}"
            if bfp else "NONE(all FP>4.26)"
        )
        bstr_s = (
            f"thr={bstrict['act_thr']:.2f} SmRec={bstrict['small_recall']:.4f} ({bstrict['small_tp']}/2310) FP/f={bstrict['fp_per_frame']:.3f} Tiles={bstrict['active_tiles_mean']:.2f}"
            if bstrict else "NONE(all FP>3.96)"
        )
        print(
            f"  >>> [Sparse Calib ep{ep:02d}] best(FP<=4.26): {bfp_s}\n"
            f"      best(FP<=3.96): {bstr_s} | best_overall: thr={bov['act_thr']:.2f} SmRec={bov['small_recall']:.4f} ({bov['small_tp']}/2310) FP/f={bov['fp_per_frame']:.3f} | {sc_sec:.1f}s",
            flush=True,
        )

        # Update best FP<=4.26
        improved = False
        if bfp is not None:
            new_key = (bfp["small_tp"], -round(bfp["fp_per_frame"], 3), -round(bfp["active_tiles_mean"], 2))
            old_key = (
                best_fp_comp["metrics"]["small_tp"],
                -round(best_fp_comp["metrics"]["fp_per_frame"], 3),
                -round(best_fp_comp["metrics"]["active_tiles_mean"], 2),
            ) if best_fp_comp else (-1, -999.0, -999.0)
            if new_key > old_key:
                torch.save({
                    "stage": "exp2c_cont", "epoch": ep, "global_step": global_step, "arch": "mnv3_small",
                    "model": student.state_dict(), "locked_act_thr": bfp["act_thr"], "calib_sparse_metrics": bfp,
                }, best_fp_comp_path)
                best_fp_comp = {"epoch": ep, "global_step": global_step, "ckpt_path": best_fp_comp_path, "metrics": bfp}
                print(f"  *** NEW EXP2C BEST (FP<=4.26) at Ep {ep:02d}: SmRec={bfp['small_recall']:.4f} ({bfp['small_tp']}/2310, delta_vs_Ep03={bfp['small_tp']-EP03_CALIB_REF['small_tp']:+d}) | FP/f={bfp['fp_per_frame']:.3f} | thr={bfp['act_thr']:.2f} ***", flush=True)
            if bfp["small_tp"] > best_tp_track:
                best_tp_track = bfp["small_tp"]
                improved = True

        if bstrict is not None:
            if (best_strict_fp is None) or (bstrict["small_tp"] > best_strict_fp["metrics"]["small_tp"]):
                torch.save({
                    "stage": "exp2c_cont", "epoch": ep, "global_step": global_step, "arch": "mnv3_small",
                    "model": student.state_dict(), "locked_act_thr": bstrict["act_thr"], "calib_sparse_metrics": bstrict,
                }, best_strict_fp_path)
                best_strict_fp = {"epoch": ep, "global_step": global_step, "ckpt_path": best_strict_fp_path, "metrics": bstrict}

        if (best_overall is None) or (bov["small_tp"] > best_overall["metrics"]["small_tp"]):
            torch.save({
                "stage": "exp2c_cont", "epoch": ep, "global_step": global_step, "arch": "mnv3_small",
                "model": student.state_dict(), "locked_act_thr": bov["act_thr"], "calib_sparse_metrics": bov,
            }, best_overall_path)
            best_overall = {"epoch": ep, "global_step": global_step, "ckpt_path": best_overall_path, "metrics": bov}

        # Persist logs & verified full checkpoint every epoch
        with open(calib_json_path, "w", encoding="utf-8") as f:
            json.dump(sparse_calibs, f, indent=2, ensure_ascii=False)
        with open(log_json_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

        ep_ckpt_path = os.path.join(weights_dir, f"exp2c_ckpt_ep{ep:02d}.pth")
        full_state = {
            "stage": "exp2c_cont",
            "epoch": ep,
            "global_step": global_step,
            "arch": "mnv3_small",
            "model": student.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "history": history,
            "sparse_calibs": sparse_calibs,
            "best_dense_key": list(best_dense_key),
            "exp2c_best_fp_comp": best_fp_comp,
            "exp2c_best_strict_fp": best_strict_fp,
            "exp2c_best_overall": best_overall,
            "kept_full_ckpts": list(kept_full_ckpts),
        }
        save_verified_full_checkpoint(full_state, ep_ckpt_path, kept_full_ckpts, keep_n=2)

        if improved:
            no_improve_count = 0
        else:
            no_improve_count += 1
            print(f"  [PLATEAU CHECK] No calib FP<=4.26 gain above {best_tp_track} ({no_improve_count}/{args.plateau_patience})", flush=True)
            if no_improve_count >= args.plateau_patience:
                print(f"=== EARLY STOP EXP2C: {args.plateau_patience} consecutive epochs without calib recall gain ===", flush=True)
                break

    # Final single untouched EVAL confirmation on winning Exp2c checkpoint (if better than Ep03 on calib)
    eval_confirmation = None
    beats_ep03 = (best_fp_comp is not None) and (best_fp_comp["metrics"]["small_tp"] > EP03_CALIB_REF["small_tp"])
    print("\n=== EXP2C TRAINING COMPLETE -> SINGLE UNTOUCHED EVAL CONFIRMATION ===", flush=True)
    eval_cached = preload_split(eval_recs, num_classes, device)
    assert len(eval_cached) == 412, f"Expected 412 eval frames, got {len(eval_cached)}"

    if best_fp_comp is not None and os.path.isfile(best_fp_comp["ckpt_path"]):
        win_ck = torch.load(best_fp_comp["ckpt_path"], map_location=device, weights_only=False)
        student.load_state_dict(win_ck["model"], strict=True)
        student.eval()
        win_thr = float(best_fp_comp["metrics"]["act_thr"])
        m_sp, m_dn, parity = run_eval_with_parity(student, eval_cached, device, num_classes=num_classes, act_thresh=win_thr)
        eval_confirmation = {
            "gpu": torch.cuda.get_device_name(0),
            "ckpt_path": best_fp_comp["ckpt_path"],
            "epoch": best_fp_comp["epoch"],
            "global_step": best_fp_comp["global_step"],
            "locked_act_thr": win_thr,
            "beats_ep03_on_calib": beats_ep03,
            "calib_metrics": best_fp_comp["metrics"],
            "eval_sparse": m_sp,
            "eval_dense": m_dn,
            "eval_box_parity_pytorch": parity,
        }
        sp_par = parity["small_class_agnostic"]
        print(
            f"[EXP2C EVAL] Ep {best_fp_comp['epoch']:02d} (thr={win_thr:.2f}) | "
            f"Sparse SmRec={m_sp['small_recall']*100:.2f}% ({m_sp['small_tp']}/{m_sp['small_total']}, cls={m_sp['small_recall_class_aware']*100:.2f}%) | "
            f"AP_small={m_sp['AP_small']:.4f} AP50={m_sp['AP50']:.4f} mAP50-95={m_sp['mAP50_95']:.4f} | "
            f"FP/f={m_sp['fp_per_frame']:.3f} | Tiles={m_sp['active_tiles_mean']:.2f} ({m_sp['active_tile_pct']:.2f}%)",
            flush=True,
        )
        print(
            f"[EXP2C BOX PARITY] total={sp_par['total_gt']} | dense={sp_par['dense_hits']} sparse={sp_par['sparse_hits']} | "
            f"both={sp_par['both_hits']} dense_only={sp_par['dense_only_hits']} sparse_only={sp_par['sparse_only_hits']} | exact_same={sp_par['exact_same_gt_set']}",
            flush=True,
        )

    summary = {
        "stage": "exp2c_mnv3_full8930_cont",
        "resumed_from": args.resume_from,
        "ep03_calib_reference": EP03_CALIB_REF,
        "beats_ep03_on_calib": beats_ep03,
        "best_fp_compliant": best_fp_comp,
        "best_strict_fp396": best_strict_fp,
        "best_overall_recall": best_overall,
        "eval_confirmation": eval_confirmation,
        "final_epoch": history[-1]["epoch"] if history else start_epoch - 1,
        "final_global_step": global_step,
    }
    summary_path = os.path.join(results_dir, "exp2c_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"=== EXP2C SUMMARY SAVED -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
