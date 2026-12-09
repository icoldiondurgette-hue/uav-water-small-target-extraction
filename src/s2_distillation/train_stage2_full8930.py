#!/usr/bin/env python3
"""
Stage 2 Full-Train Runner (Official SeaDronesSee ODv2 Full Train: 8,930 images):
  - Same ImageNet-pretrained MobileNetV3-Small architecture & exact same initialization
    (`stage2_mnv3_init_seed42.pth`) as the 1,800-image Stage 2 control group.
  - Same regular S2 distillation (no S3 hard-tile weighting), GT supervision, frozen Teacher v0_base,
    1024x768, effective batch=8, FP16, differential LR (encoder 5e-5, other 2e-4), seed=42.
  - Tracks cumulative optimizer steps (`global_step`):
      * Evaluates explicitly at the exact original Stage 2 optimizer step budget (`budget_steps = 5400`,
        matching 225 steps/ep * 24 epochs of the 1,800-image run) AND at every full epoch (~1,116 steps).
      * Automatically decides extension past 5,400 steps up to max_epochs (default 10) based on
        calib recall & FP trend; stops immediately on first epoch/milestone meeting BOTH criteria
        (after reloading saved checkpoint from disk to re-verify once!).
  - Every epoch saves a COMPLETE verified resumable checkpoint (model, optimizer, scheduler, scaler,
    py/np/torch/cuda RNG states, stage, epoch, global_step), verifies readability via torch.load,
    keeps the latest 2 verified complete checkpoints, and separately saves best weights.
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
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from p2_block_detector import V0BaseClosedLoopDetector
from train_eval_exp1_closedloop import SeqDetDataset, collate_det, seed_everything
from mnv3_student import MobileNetV3SmallStudentDetector
from distill_losses import match_teacher_small_tiles_for_batch, compute_student_distill_loss
from train_student_exp2 import quick_eval_calib_dense
from eval_and_trt_exp2 import preload_split, run_eval_mode_pytorch
from run_exp2b_train import (
    EXP2_THR_GRID,
    TARGET_MAX_FP,
    TARGET_SMALL_REC,
    TARGET_SMALL_TP,
    TEACHER_CKPT_DEFAULT,
    calibrate_sparse_on_calib,
)


def save_verified_full_checkpoint(state: dict, ckpt_path: str, keep_paths_list: list, keep_n: int = 2):
    """Atomic save -> torch.load readability verification -> prune older full checkpoints keeping latest keep_n."""
    tmp_path = ckpt_path + ".tmp"
    torch.save(state, tmp_path)
    # Verify readability before replacing & pruning
    chk = torch.load(tmp_path, map_location="cpu", weights_only=False)
    for req_k in ["model", "optimizer", "scheduler", "scaler", "py_rng", "np_rng", "torch_rng", "stage", "epoch", "global_step"]:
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
                print(f"  [CKPT PRUNED] Removed old full ckpt {os.path.basename(old_p)} (keeping latest {keep_n})", flush=True)
            except OSError as e:
                print(f"  [CKPT WARN] Failed to remove {old_p}: {e}", flush=True)


def find_latest_readable_full_ckpt(weights_dir: str, prefix: str = "stage2_full_ckpt_ep"):
    cands = sorted(glob.glob(os.path.join(weights_dir, f"{prefix}*.pth")), reverse=True)
    for p in cands:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if "model" in ck and "optimizer" in ck and "global_step" in ck:
                return p, ck
        except Exception as e:
            print(f"[RESUME WARN] Skipping unreadable checkpoint {p}: {e}", flush=True)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3")
    ap.add_argument("--manifest", default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3/split_manifest_full8930.json")
    ap.add_argument("--init-weights", default="/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3/weights/stage2_mnv3_init_seed42.pth")
    ap.add_argument("--teacher-ckpt", default=TEACHER_CKPT_DEFAULT)
    ap.add_argument("--max-epochs", type=int, default=10, help="Up to 10 full epochs (~11,160 steps); evaluated at budget step 5,400 first")
    ap.add_argument("--budget-steps", type=int, default=5400, help="Original Stage 2 optimizer step budget (225 steps/ep * 24 ep = 5,400)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--enc-lr", type=float, default=5e-5)
    ap.add_argument("--other-lr", type=float, default=2e-4)
    ap.add_argument("--eta-min", type=float, default=1e-6)
    ap.add_argument("--mid-dim", type=int, default=64)
    ap.add_argument("--w-feat", type=float, default=0.25)
    ap.add_argument("--w-actkd", type=float, default=0.10)
    ap.add_argument("--w-keep", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    stage_tag = "stage2_full"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = os.path.join(args.out_dir, "weights")
    logs_dir = os.path.join(args.out_dir, "logs")
    results_dir = os.path.join(args.out_dir, "results")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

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

    # Build Student from IDENTICAL initial weights as Stage 2 control group
    seed_everything(args.seed)
    student = MobileNetV3SmallStudentDetector(
        num_classes=num_classes, mid_dim=args.mid_dim, out_dim=64, head_dim=128, head_convs=4, pretrained=False
    ).to(device)
    init_ck = torch.load(args.init_weights, map_location=device, weights_only=False)
    student.load_state_dict(init_ck["model"] if "model" in init_ck else init_ck, strict=True)

    param_groups = student.get_param_groups(enc_lr=args.enc_lr, other_lr=args.other_lr, weight_decay=1e-2)
    opt = torch.optim.AdamW(param_groups)
    steps_per_epoch = len(train_ds) // (args.batch_size * args.grad_accum)
    total_planned_steps = steps_per_epoch * args.max_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_planned_steps, eta_min=args.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tot_p = sum(p.numel() for p in student.parameters()) / 1e6
    p2_p = sum(p.numel() for p in student.p2_head.parameters()) / 1e6

    best_dense_path = os.path.join(weights_dir, f"{stage_tag}_best_dense.pth")
    closest_sparse_path = os.path.join(weights_dir, f"{stage_tag}_closest_sparse.pth")
    best_overall_sparse_path = os.path.join(weights_dir, f"{stage_tag}_best_overall_sparse.pth")
    budget_ckpt_path = os.path.join(weights_dir, f"{stage_tag}_step{args.budget_steps}.pth")
    log_json_path = os.path.join(logs_dir, f"{stage_tag}_train_log.json")
    log_csv_path = os.path.join(logs_dir, f"{stage_tag}_train_log.csv")
    calib_json_path = os.path.join(logs_dir, f"{stage_tag}_sparse_calibs.json")
    summary_path = os.path.join(results_dir, f"{stage_tag}_summary.json")

    start_epoch = 1
    global_step = 0
    history = []
    sparse_calibs = []
    best_dense_key = (-1.0, -1.0)
    best_closest_fp_rec = None
    best_closest_overall = None
    budget_eval_done = False
    budget_eval_record = None
    kept_full_ckpts = []

    if args.resume:
        res_p, ck = find_latest_readable_full_ckpt(weights_dir, prefix=f"{stage_tag}_ckpt_ep")
        if ck is not None:
            student.load_state_dict(ck["model"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            start_epoch = int(ck["epoch"]) + 1
            global_step = int(ck["global_step"])
            history = ck.get("history", [])
            sparse_calibs = ck.get("sparse_calibs", [])
            best_dense_key = tuple(ck.get("best_dense_key", (-1.0, -1.0)))
            best_closest_fp_rec = ck.get("best_closest_fp_rec", None)
            best_closest_overall = ck.get("best_closest_overall", None)
            budget_eval_done = bool(ck.get("budget_eval_done", False))
            budget_eval_record = ck.get("budget_eval_record", None)
            kept_full_ckpts = [p for p in ck.get("kept_full_ckpts", [res_p]) if os.path.isfile(p)]
            if "py_rng" in ck:
                random.setstate(ck["py_rng"])
            if "np_rng" in ck:
                np.random.set_state(ck["np_rng"])
            if "torch_rng" in ck:
                torch.set_rng_state(ck["torch_rng"].cpu())
            if "cuda_rng" in ck and ck["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
            print(f"[{stage_tag}] Resumed from {os.path.basename(res_p)} (ep={start_epoch-1}, global_step={global_step})", flush=True)

    run_config = {
        "stage": "stage2_full_8930",
        "arch": "mnv3_small",
        "init_weights": args.init_weights,
        "train_images": len(train_ds),
        "steps_per_epoch": steps_per_epoch,
        "budget_steps_matching_orig_stage2": args.budget_steps,
        "max_epochs": args.max_epochs,
        "total_planned_steps": total_planned_steps,
        "params_total_m": round(tot_p, 3),
        "params_s2_m": round(tot_p - p2_p, 3),
        "params_p2_m": round(p2_p, 3),
        "enc_channels": list(student.enc_channels),
        "mid_dim": args.mid_dim,
        "distill_mode": "S2_uniform_no_hard_weight",
        "loss_weights": {"w_feat": args.w_feat, "w_actkd": args.w_actkd, "w_keep": args.w_keep},
        "optimizer": "AdamW",
        "weight_decay": 1e-2,
        "init_lrs": [args.enc_lr, args.other_lr],
        "scheduler": f"step-wise CosineAnnealingLR(T_max={total_planned_steps}, eta_min={args.eta_min})",
        "img_size": [1024, 768],
        "effective_batch_size": args.batch_size * args.grad_accum,
        "fp16": True,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(os.path.join(logs_dir, f"{stage_tag}_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    print(
        f"=== START {stage_tag.upper()} (mnv3_small, {tot_p:.3f}M / S2={tot_p-p2_p:.3f}M) | "
        f"train={len(train_ds)} ({steps_per_epoch} steps/ep) | budget_milestone={args.budget_steps} steps | "
        f"max_epochs={args.max_epochs} | lrs={[args.enc_lr, args.other_lr]} ===",
        flush=True,
    )

    target_reached_info = None
    no_improve_epochs_post_budget = 0
    best_post_budget_metric = (-1, -999.0)  # (best_tp_at_fp_ok_or_overall, -fp)

    def _run_calib_and_check(tag_label: str, ep_num: int, step_num: int):
        nonlocal best_closest_fp_rec, best_closest_overall, target_reached_info
        t_sc0 = time.perf_counter()
        cal = calibrate_sparse_on_calib(student, calib_cached, device, num_classes=num_classes)
        sc_sec = time.perf_counter() - t_sc0
        cal_entry = {"tag": tag_label, "epoch": ep_num, "global_step": step_num, "calib_sec": round(sc_sec, 1), **cal}
        sparse_calibs.append(cal_entry)

        bfp = cal["best_fp_compliant"]
        bov = cal["best_overall_recall"]
        bfp_str = (
            f"thr={bfp['act_thr']:.2f} SmRec={bfp['small_recall']:.4f} ({bfp['small_tp']}/2310) "
            f"FP/f={bfp['fp_per_frame']:.3f} Tiles={bfp['active_tiles_mean']:.2f}"
            if bfp else "NONE(all FP>4.26)"
        )
        print(
            f"  >>> [Sparse Calib {tag_label} | step={step_num}] target_met={cal['target_met']} | "
            f"best(FP<=4.26): {bfp_str} | "
            f"best_overall: thr={bov['act_thr']:.2f} SmRec={bov['small_recall']:.4f} ({bov['small_tp']}/2310) FP/f={bov['fp_per_frame']:.3f} | {sc_sec:.1f}s",
            flush=True,
        )

        if bfp is not None:
            if (best_closest_fp_rec is None) or (
                (bfp["small_tp"], -bfp["active_tiles_mean"]) > (best_closest_fp_rec["metrics"]["small_tp"], -best_closest_fp_rec["metrics"]["active_tiles_mean"])
            ):
                torch.save({
                    "stage": stage_tag, "epoch": ep_num, "global_step": step_num, "arch": "mnv3_small",
                    "model": student.state_dict(), "locked_act_thr": bfp["act_thr"],
                    "calib_sparse_metrics": bfp, "config": run_config,
                }, closest_sparse_path)
                best_closest_fp_rec = {"tag": tag_label, "epoch": ep_num, "global_step": step_num, "ckpt_path": closest_sparse_path, "metrics": bfp}

        if (best_closest_overall is None) or (bov["small_tp"] > best_closest_overall["metrics"]["small_tp"]):
            torch.save({
                "stage": stage_tag, "epoch": ep_num, "global_step": step_num, "arch": "mnv3_small",
                "model": student.state_dict(), "locked_act_thr": bov["act_thr"],
                "calib_sparse_metrics": bov, "config": run_config,
            }, best_overall_sparse_path)
            best_closest_overall = {"tag": tag_label, "epoch": ep_num, "global_step": step_num, "ckpt_path": best_overall_sparse_path, "metrics": bov}

        with open(calib_json_path, "w", encoding="utf-8") as f:
            json.dump(sparse_calibs, f, indent=2, ensure_ascii=False)

        if cal["target_met"]:
            sel = cal["selected"]
            locked_thr = sel["act_thr"]
            met_ckpt_path = os.path.join(weights_dir, f"{stage_tag}_target_met_{tag_label}.pth")
            torch.save({
                "stage": stage_tag, "epoch": ep_num, "global_step": step_num, "arch": "mnv3_small",
                "model": student.state_dict(), "locked_act_thr": locked_thr,
                "calib_sparse_metrics": sel, "config": run_config,
            }, met_ckpt_path)

            print(f"  *** TARGET MET at {tag_label} (step={step_num}, thr={locked_thr:.2f})! Reloading {met_ckpt_path} to re-verify on calib... ***", flush=True)
            re_mod = MobileNetV3SmallStudentDetector(
                num_classes=num_classes, mid_dim=args.mid_dim, out_dim=64, head_dim=128, head_convs=4, pretrained=False
            ).to(device)
            re_ck = torch.load(met_ckpt_path, map_location=device, weights_only=False)
            re_mod.load_state_dict(re_ck["model"], strict=True)
            re_mod.eval()
            re_m, _, _, _ = run_eval_mode_pytorch(
                re_mod, calib_cached, device, num_classes=num_classes,
                act_thresh=locked_thr, force_dense=False, score_thresh=0.30, warmup=5,
            )
            re_ok = (re_m["small_tp"] >= TARGET_SMALL_TP) and (re_m["small_recall"] >= TARGET_SMALL_REC - 1e-9) and (re_m["fp_per_frame"] <= TARGET_MAX_FP + 1e-9)
            print(
                f"  *** RE-VERIFY RESULT: ok={re_ok} | SmRec={re_m['small_recall']:.4f} ({re_m['small_tp']}/{re_m['small_total']}) "
                f"| FP/f={re_m['fp_per_frame']:.3f} | Tiles={re_m['active_tiles_mean']:.2f} ***",
                flush=True,
            )
            del re_mod
            if re_ok:
                target_reached_info = {
                    "tag": tag_label,
                    "epoch": ep_num,
                    "global_step": step_num,
                    "ckpt_path": met_ckpt_path,
                    "locked_act_thr": locked_thr,
                    "calib_initial": sel,
                    "calib_reverified": re_m,
                }
        return cal_entry

    stop_early_plateau = False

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
                sched.step()
                global_step += 1

            for k in sums:
                sums[k] += ld[k]
            cnts["n_pos_tiles"] += ld["n_pos_tiles"]
            cnts["n_hard_tiles"] += ld["n_hard_tiles"]
            cnts["steps"] += 1

            if step_i % 200 == 0 or step_i == len(train_loader):
                elap = time.perf_counter() - t_ep0
                cur_lrs = [round(float(pg["lr"]), 8) for pg in opt.param_groups]
                print(
                    f"  [{stage_tag}] Ep {ep:02d} step {step_i:4d}/{len(train_loader)} (global={global_step}) | "
                    f"avg_tot={sums['total']/cnts['steps']:.4f} (gt={sums['l_gt']/cnts['steps']:.4f}) | lrs={cur_lrs} | {elap:.0f}s",
                    flush=True,
                )

            # Explicit evaluation at exact original Stage 2 optimizer step budget (5,400 steps)
            if (not budget_eval_done) and (global_step >= args.budget_steps):
                budget_eval_done = True
                print(f"\n=== REACHED ORIGINAL STAGE 2 STEP BUDGET (global_step={global_step} >= {args.budget_steps}) -> CALIBRATING ON CALIB ===", flush=True)
                budget_dense = quick_eval_calib_dense(student, calib_ds, device, num_classes=num_classes, score_thresh=0.30)
                print(f"  [Budget Step {global_step}] calib_dense SmRec={budget_dense['calib_small_recall']:.4f} FP/f={budget_dense['calib_fp_per_frame']:.3f} F1={budget_dense['calib_f1']:.4f}", flush=True)
                cal_b = _run_calib_and_check(f"step{global_step}", ep, global_step)
                budget_eval_record = {"global_step": global_step, "epoch": ep, "calib_dense": budget_dense, "calib_sparse": cal_b}
                # Save milestone checkpoint
                torch.save({
                    "stage": stage_tag, "epoch": ep, "global_step": global_step, "arch": "mnv3_small",
                    "model": student.state_dict(), "budget_eval_record": budget_eval_record, "config": run_config,
                }, budget_ckpt_path)
                if target_reached_info is not None:
                    break
                student.train()

        train_sec = time.perf_counter() - t_ep0
        cur_lrs = [round(float(pg["lr"]), 8) for pg in opt.param_groups]

        if target_reached_info is None:
            t_ev0 = time.perf_counter()
            calib_dense = quick_eval_calib_dense(student, calib_ds, device, num_classes=num_classes, score_thresh=0.30)
            eval_sec = time.perf_counter() - t_ev0
            row = {
                "stage": stage_tag,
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
                torch.save({
                    "stage": stage_tag, "epoch": ep, "global_step": global_step, "arch": "mnv3_small",
                    "model": student.state_dict(), "calib_dense": calib_dense, "config": run_config,
                }, best_dense_path)

            print(
                f"[{stage_tag}] Ep {ep:02d}/{args.max_epochs:02d} (step={global_step}) | lrs={cur_lrs} | tot={row['train_total']:.4f} | "
                f"calib_dense SmRec={row['calib_small_recall']:.4f} FP/f={row['calib_fp_per_frame']:.3f} F1={row['calib_f1']:.4f} "
                f"{'*BEST_DENSE*' if is_best_dense else ''} | {train_sec:.1f}s+{eval_sec:.1f}s",
                flush=True,
            )

            # Full-train epoch = ~1,116 steps (~5x a 1,800-img epoch) -> run sparse calib every epoch!
            cal_ep = _run_calib_and_check(f"ep{ep:02d}", ep, global_step)

            # Post-budget plateau check: if past budget_steps and neither FP-compliant recall nor overall recall improves for 3 epochs, stop cleanly
            if budget_eval_done and target_reached_info is None:
                bfp = cal_ep["best_fp_compliant"]
                bov = cal_ep["best_overall_recall"]
                score_key = (bfp["small_tp"], -bfp["fp_per_frame"]) if bfp is not None else (bov["small_tp"] - 5000, -bov["fp_per_frame"])
                if score_key > best_post_budget_metric:
                    best_post_budget_metric = score_key
                    no_improve_epochs_post_budget = 0
                else:
                    no_improve_epochs_post_budget += 1
                    print(f"  [POST-BUDGET TREND] No improvement count = {no_improve_epochs_post_budget}/3 (best={best_post_budget_metric}, cur={score_key})", flush=True)
                    if no_improve_epochs_post_budget >= 3:
                        stop_early_plateau = True

        # Save verified COMPLETE resumable checkpoint every epoch, keeping latest 2 verified checkpoints
        ep_full_ckpt_path = os.path.join(weights_dir, f"{stage_tag}_ckpt_ep{ep:02d}.pth")
        full_state = {
            "stage": stage_tag,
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
            "best_closest_fp_rec": best_closest_fp_rec,
            "best_closest_overall": best_closest_overall,
            "budget_eval_done": budget_eval_done,
            "budget_eval_record": budget_eval_record,
            "kept_full_ckpts": list(kept_full_ckpts),
            "config": run_config,
        }
        save_verified_full_checkpoint(full_state, ep_full_ckpt_path, kept_full_ckpts, keep_n=2)

        if history:
            with open(log_json_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
            with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                w.writeheader()
                w.writerows(history)

        if target_reached_info is not None:
            print(f"=== EARLY STOP {stage_tag.upper()}: TARGET MET & RE-VERIFIED AT {target_reached_info['tag']} (step={target_reached_info['global_step']})! ===", flush=True)
            break
        if stop_early_plateau:
            print(f"=== EARLY STOP {stage_tag.upper()}: POST-BUDGET PLATEAU (3 epochs without gain after step {args.budget_steps}) ===", flush=True)
            break

    summary = {
        "stage": stage_tag,
        "arch": "mnv3_small",
        "target_met": target_reached_info is not None,
        "target_reached_info": target_reached_info,
        "budget_eval_record": budget_eval_record,
        "best_closest_fp_compliant": best_closest_fp_rec,
        "best_closest_overall_recall": best_closest_overall,
        "best_dense_ckpt": best_dense_path,
        "kept_latest_full_ckpts": kept_full_ckpts,
        "epochs_completed": len(history),
        "final_global_step": global_step,
        "stopped_by_plateau": stop_early_plateau,
        "config": run_config,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"=== {stage_tag.upper()} SUMMARY SAVED -> {summary_path} (target_met={summary['target_met']}) ===", flush=True)


if __name__ == "__main__":
    main()
