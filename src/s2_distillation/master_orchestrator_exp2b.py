#!/usr/bin/env python3
"""
Continuous Master Orchestrator (executed inside a SINGLE persistent `colab exec --timeout 0` job):
  1. Verifies Stage 1 summary & Drive checkpoints (already finished 6 epochs, target_met=False).
  2. Immediately builds & audits the full 8,930-image training manifest (`split_manifest_full8930.json`,
     retaining exact original calib/eval/legacy354) AND saves the deterministic seed=42 MobileNetV3-Small
     initialization (`stage2_mnv3_init_seed42.pth`) on CPU while the running Stage 2 (1,800-image control)
     process continues uninterrupted on GPU.
  3. Attaches to & streams the running Stage 2 control process (PID in /content/stage2.pid) until it finishes,
     guaranteeing continuous stdout output so `colab exec` never idles.
  4. If Stage 2 control met BOTH stop criteria -> runs final independent `eval` confirmation and finishes!
  5. Otherwise -> immediately runs Stage 2 Full-Train (8,930 images) from the IDENTICAL initialization
     as a foreground child process, streaming every progress line to BOTH `colab exec` stdout and Drive log,
     waiting until target is met (re-verified) or budget/plateau finishes!
  6. Runs ONE final confirmation evaluation on untouched independent `eval` (412 frames, 2,303 small targets)
     and writes `results/master_final_report.json`.
"""
import json
import os
import subprocess
import sys
import time
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_splits import _scan_yolo_split, _count_split_boxes
from p2_block_detector import V0BaseClosedLoopDetector
from mnv3_student import MobileNetV3SmallStudentDetector
from train_eval_exp1_closedloop import seed_everything

EXP2_DIR = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2_s2_distillation"
OUT_DIR = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3"
TEACHER_CKPT = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights/exp1_v0base_seadronessee_fixed.pth"
DATA_ROOT = "/content/data/seadronessee"


def build_full_train_manifest(out_manifest_path: str):
    if os.path.isfile(out_manifest_path):
        m = json.load(open(out_manifest_path, "r", encoding="utf-8"))
        print(f"[PREP] Reusing existing full manifest: train={m['split_stats']['train']['n_frames']} calib={m['split_stats']['calib']['n_frames']} eval={m['split_stats']['eval']['n_frames']}", flush=True)
        return m

    orig_m = json.load(open(os.path.join(EXP2_DIR, "split_manifest.json"), "r", encoding="utf-8"))
    tr_all, tr_prov, tr_dups = _scan_yolo_split(DATA_ROOT, "train")
    val_stems = set()
    for sp in ["legacy354", "calib", "eval"]:
        val_stems.update(r["stem"] for r in orig_m["splits"][sp])
    tr_clean = [r for r in tr_all if r["stem"] not in val_stems]
    assert len(tr_clean) > 0, "Empty full train split"

    # Audit zero stem overlap
    tr_stems = {r["stem"] for r in tr_clean}
    for sp in ["legacy354", "calib", "eval"]:
        sp_stems = {r["stem"] for r in orig_m["splits"][sp]}
        assert len(tr_stems & sp_stems) == 0, f"Overlap detected between full train and {sp}"

    tot_b, sm_b = _count_split_boxes(tr_clean)
    unique_seqs = sorted({r["seq_id"] for r in tr_clean})

    full_m = json.loads(json.dumps(orig_m))
    full_m["train_split_type"] = "official_full_train"
    full_m["train_sequence_provenance"] = tr_prov
    full_m["splits"]["train"] = [
        {"img": r["img"], "ann": r["ann"], "fid": r["fid"], "stem": r["stem"], "seq_id": r["seq_id"]}
        for r in tr_clean
    ]
    full_m["split_stats"]["train"] = {
        "n_frames": len(tr_clean),
        "n_sequences": len(unique_seqs),
        "seq_ids": unique_seqs[:20],
        "total_boxes": tot_b,
        "small_boxes_le_1024": sm_b,
    }
    full_m["stem_overlaps"]["train_vs_legacy354"] = 0
    full_m["stem_overlaps"]["train_vs_calib"] = 0
    full_m["stem_overlaps"]["train_vs_eval"] = 0

    with open(out_manifest_path, "w", encoding="utf-8") as f:
        json.dump(full_m, f, indent=2, ensure_ascii=False)
    print(
        f"[PREP] Built full train manifest -> {out_manifest_path} | "
        f"train={len(tr_clean)} imgs ({tot_b} boxes, {sm_b} small), "
        f"calib={full_m['split_stats']['calib']['n_frames']} ({full_m['split_stats']['calib']['small_boxes_le_1024']} small), "
        f"eval={full_m['split_stats']['eval']['n_frames']} ({full_m['split_stats']['eval']['small_boxes_le_1024']} small)",
        flush=True,
    )
    return full_m


def ensure_stage2_mnv3_init(init_path: str, num_classes: int = 5):
    if os.path.isfile(init_path):
        print(f"[PREP] Reusing existing Stage 2 init weights: {init_path}", flush=True)
        return
    # Exact identical CPU deterministic initialization matching run_exp2b_train.py --stage 2 (seed=42)
    seed_everything(42)
    student = MobileNetV3SmallStudentDetector(
        num_classes=num_classes, mid_dim=64, out_dim=64, head_dim=128, head_convs=4, pretrained=True
    )
    teacher = V0BaseClosedLoopDetector(
        num_classes=num_classes, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
    )
    t_ck = torch.load(TEACHER_CKPT, map_location="cpu", weights_only=False)
    teacher.load_state_dict(t_ck["model"] if "model" in t_ck else t_ck, strict=True)
    student.p2_head.load_state_dict(teacher.p2_head.state_dict(), strict=True)
    torch.save({
        "arch": "mnv3_small",
        "seed": 42,
        "init_desc": f"imagenet_pretrained:mobilenetv3_small_100+teacher_p2_head:{TEACHER_CKPT}",
        "model": student.state_dict(),
    }, init_path)
    del teacher, student
    print(f"[PREP] Saved deterministic Stage 2 init snapshot -> {init_path}", flush=True)


def _pid_alive_non_zombie(pid: int) -> bool:
    stat_p = f"/proc/{pid}/status"
    if not os.path.isfile(stat_p):
        return False
    try:
        for line in open(stat_p, "r"):
            if line.startswith("State:"):
                return not ("Z" in line or "zombie" in line.lower())
    except OSError:
        return False
    return True


def tail_running_process(pid_file: str, log_file: str, label: str):
    if not os.path.isfile(pid_file):
        print(f"[TRACK] No PID file {pid_file}; skipping wait.", flush=True)
        return
    pid = int(open(pid_file).read().strip())
    print(f"[TRACK] Following running {label} (PID {pid}) streaming {log_file} ...", flush=True)
    pos = 0
    last_hb = time.perf_counter()
    if os.path.isfile(log_file):
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            existing = f.read()
            pos = f.tell()
            if existing:
                print(existing.rstrip(), flush=True)
    while _pid_alive_non_zombie(pid):
        if os.path.isfile(log_file):
            with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                f.seek(pos)
                chunk = f.read()
                if chunk:
                    pos = f.tell()
                    print(chunk.rstrip(), flush=True)
                    last_hb = time.perf_counter()
        if time.perf_counter() - last_hb >= 60.0:
            gpu_stat = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader"]
            ).decode().strip()
            print(f"[HEARTBEAT | {label} PID {pid} alive] GPU={gpu_stat}", flush=True)
            last_hb = time.perf_counter()
        time.sleep(5.0)
    # Drain remaining log tail
    if os.path.isfile(log_file):
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            rem = f.read()
            if rem:
                print(rem.rstrip(), flush=True)
    print(f"[TRACK] {label} (PID {pid}) exited.", flush=True)


def run_streaming_cmd(cmd: list, tee_log_path: str):
    print(f"\n[EXEC] {' '.join(cmd)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(tee_log_path)), exist_ok=True)
    with open(tee_log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return rc


def main():
    print("============================================================", flush=True)
    print("MASTER CONTINUOUS ORCHESTRATOR — EXP2B (A100)", flush=True)
    print("============================================================", flush=True)

    # 1. Verify Stage 1
    s1_sum_p = os.path.join(OUT_DIR, "results", "stage1_summary.json")
    assert os.path.isfile(s1_sum_p), f"Missing {s1_sum_p}"
    s1_sum = json.load(open(s1_sum_p, "r", encoding="utf-8"))
    print(f"[STAGE 1 CHECK] completed={s1_sum['epochs_completed']} ep, target_met={s1_sum['target_met']}, best_overall={s1_sum['best_closest_overall_recall']['metrics']['small_recall']:.4f}", flush=True)

    # 2. Pre-stage Full-Train manifest & deterministic init snapshot while Stage 2 control runs!
    full_manifest_p = os.path.join(OUT_DIR, "split_manifest_full8930.json")
    init_weights_p = os.path.join(OUT_DIR, "weights", "stage2_mnv3_init_seed42.pth")
    build_full_train_manifest(full_manifest_p)
    ensure_stage2_mnv3_init(init_weights_p, num_classes=5)

    # 3. Follow running Stage 2 (1,800-image control group) until completion
    s2_ctrl_sum_p = os.path.join(OUT_DIR, "results", "stage2_summary.json")
    if not os.path.isfile(s2_ctrl_sum_p):
        tail_running_process("/content/stage2.pid", os.path.join(OUT_DIR, "logs", "stage2_stdout.log"), "Stage2-1800-Control")
        if not os.path.isfile(s2_ctrl_sum_p):
            # If interrupted before finishing, resume cleanly in foreground
            run_streaming_cmd([
                "python3", "-u", "/content/exp2b_code/run_exp2b_train.py",
                "--stage", "2", "--out-dir", OUT_DIR, "--epochs", "24",
                "--batch-size", "8", "--enc-lr", "5e-5", "--other-lr", "2e-4", "--eta-min", "1e-6",
                "--mid-dim", "64", "--seed", "42", "--resume-stage",
            ], os.path.join(OUT_DIR, "logs", "stage2_stdout.log"))

    s2_ctrl_sum = json.load(open(s2_ctrl_sum_p, "r", encoding="utf-8"))
    print(f"\n[STAGE 2 CONTROL (1800) SUMMARY] target_met={s2_ctrl_sum['target_met']} epochs={s2_ctrl_sum['epochs_completed']}", flush=True)

    final_winner = None
    s2_full_sum = None
    if s2_ctrl_sum["target_met"]:
        info = s2_ctrl_sum["target_reached_info"]
        final_winner = {
            "status": "TARGET_MET",
            "winning_stage": "stage2_1800_control",
            "arch": "mnv3_small",
            "ckpt_path": info["ckpt_path"],
            "locked_act_thr": info["locked_act_thr"],
            "calib_metrics": info["calib_reverified"],
        }
        print(f"*** Stage 2 Control (1,800) ALREADY MET TARGET! Skipping full train and proceeding straight to final eval. ***", flush=True)
    else:
        # 4. Launch Stage 2 Full-Train (8,930 images) from IDENTICAL init weights!
        s2_full_sum_p = os.path.join(OUT_DIR, "results", "stage2_full_summary.json")
        if not os.path.isfile(s2_full_sum_p):
            run_streaming_cmd([
                "python3", "-u", "/content/exp2b_code/train_stage2_full8930.py",
                "--out-dir", OUT_DIR,
                "--manifest", full_manifest_p,
                "--init-weights", init_weights_p,
                "--max-epochs", "10",
                "--budget-steps", "5400",
                "--batch-size", "8",
                "--enc-lr", "5e-5",
                "--other-lr", "2e-4",
                "--eta-min", "1e-6",
                "--mid-dim", "64",
                "--seed", "42",
                "--resume",
            ], os.path.join(OUT_DIR, "logs", "stage2_full_stdout.log"))

        s2_full_sum = json.load(open(s2_full_sum_p, "r", encoding="utf-8"))
        print(f"\n[STAGE 2 FULL (8930) SUMMARY] target_met={s2_full_sum['target_met']} epochs={s2_full_sum['epochs_completed']} steps={s2_full_sum['final_global_step']}", flush=True)

        if s2_full_sum["target_met"]:
            info = s2_full_sum["target_reached_info"]
            final_winner = {
                "status": "TARGET_MET",
                "winning_stage": "stage2_full_8930",
                "arch": "mnv3_small",
                "ckpt_path": info["ckpt_path"],
                "locked_act_thr": info["locked_act_thr"],
                "calib_metrics": info["calib_reverified"],
            }
        else:
            # Neither met target -> pick single closest checkpoint (prefer FP<=4.26 highest recall; else overall highest recall)
            fp_cands = []
            ov_cands = []
            for st_name, summ in [("stage2_full_8930", s2_full_sum), ("stage2_1800_control", s2_ctrl_sum), ("stage1_dsconv_cont", s1_sum)]:
                if summ.get("best_closest_fp_compliant"):
                    c = summ["best_closest_fp_compliant"]
                    fp_cands.append((c["metrics"]["small_tp"], -c["metrics"]["active_tiles_mean"], st_name, summ["arch"], c))
                if summ.get("best_closest_overall_recall"):
                    c = summ["best_closest_overall_recall"]
                    ov_cands.append((c["metrics"]["small_tp"], -c["metrics"]["fp_per_frame"], st_name, summ["arch"], c))

            if fp_cands:
                fp_cands.sort(reverse=True)
                _, _, st_name, arch, c = fp_cands[0]
            else:
                ov_cands.sort(reverse=True)
                _, _, st_name, arch, c = ov_cands[0]

            final_winner = {
                "status": "NOT_MET",
                "winning_stage": st_name,
                "arch": arch,
                "ckpt_path": c["ckpt_path"],
                "locked_act_thr": c["metrics"]["act_thr"],
                "calib_metrics": c["metrics"],
                "recall_gap_pp": round((0.6431 - c["metrics"]["small_recall"]) * 100.0, 2),
                "fp_per_frame": c["metrics"]["fp_per_frame"],
            }

    # 5. Single final confirmation on untouched independent `eval` split!
    final_eval_json = os.path.join(OUT_DIR, "results", "final_eval_confirmation.json")
    run_streaming_cmd([
        "python3", "-u", "/content/exp2b_code/eval_final_locked.py",
        "--arch", final_winner["arch"],
        "--ckpt", final_winner["ckpt_path"],
        "--act-thr", str(final_winner["locked_act_thr"]),
        "--mid-dim", "64",
        "--out-json", final_eval_json,
    ], os.path.join(OUT_DIR, "logs", "final_eval_stdout.log"))

    eval_rep = json.load(open(final_eval_json, "r", encoding="utf-8"))
    master_rep = {
        "final_decision": final_winner,
        "stage1_summary": s1_sum,
        "stage2_1800_control_summary": s2_ctrl_sum,
        "stage2_full_8930_summary": s2_full_sum,
        "final_eval_confirmation": eval_rep,
    }
    master_rep_p = os.path.join(OUT_DIR, "results", "master_final_report.json")
    with open(master_rep_p, "w", encoding="utf-8") as f:
        json.dump(master_rep, f, indent=2, ensure_ascii=False)
    print(f"\n============================================================", flush=True)
    print(f"MASTER ORCHESTRATOR COMPLETE! Status={final_winner['status']} -> {master_rep_p}", flush=True)
    print(f"============================================================", flush=True)


if __name__ == "__main__":
    main()
