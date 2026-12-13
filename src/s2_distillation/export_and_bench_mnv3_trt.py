#!/usr/bin/env python3
"""
Exp07 / Exp2b Deployment Export, Per-GT Box Parity Audit, and Same-Environment 4-Group TensorRT Benchmark.

What this script does in ONE reproducible pass on the SAME GPU & TensorRT runtime:
  1. Exports locked MobileNetV3-Small student (`stage2_full_target_met_ep03.pth`, 2.213M) into 3 single-file
     ONNX models (inlined weights, no .onnx.data sidecar) matching the exact contract of teacher v0_base:
       - mnv3_full_dense_1024x768.onnx  ([1, 3, 768, 1024])
       - mnv3_s2_1024x768.onnx          ([1, 3, 768, 1024])
       - mnv3_p2_block_dynK_40x40.onnx  (dynamic K in [1, 48], [K, 64, 40, 40])
     Verifies each with `onnx.checker.check_model` and computes exact SHA256 checksums.
  2. Loads the exact untouched `eval` split (412 frames / 2,303 small targets <= 1024 px^2) from
     `split_manifest_full8930.json` (remapping stems to extracted local `val` directory).
  3. Benchmarks 4 groups side-by-side in the EXACT same TensorRT FP16/TF32 process (strictly per-frame E2E,
     never summing per-module P95s):
       [1] Teacher Dense + S4         (v0_base full dense)
       [2] Teacher Sparse (0.60 + A)  (v0_base S2 + GPU unfold + dyn-K P2 + S4)
       [3] Student Dense + S4         (mnv3_small full dense)
       [4] Student Sparse (0.85 + A)  (mnv3_small S2 + GPU unfold + dyn-K P2 + S4)
  4. Performs exact per-GT box overlap parity audit (`both / dense_only / sparse_only / neither`) for
     Student Dense vs Student Sparse (both class-agnostic and class-aware, small & all GT boxes)
     in TensorRT (and optionally PyTorch FP16 reference), verifying whether equal total recall means
     hitting the EXACT same GT boxes or swapping boxes.
  5. Writes clean JSON, CSV, Markdown summary, and SHA256 manifest directly into `--out_dir`.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
CLOSEDLOOP_DIR = os.path.join(REPO_ROOT, "src", "closedloop_p2_s4")
for d in (SCRIPT_DIR, CLOSEDLOOP_DIR):
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)

from mnv3_student import MobileNetV3SmallStudentDetector
from s4_observability_verifier import ObservabilityClosedLoopVerifier
from eval_metrics import evaluate_detection_detailed
from bench_trt_e2e_p95 import (
    TRTModule,
    build_or_load_trt_engine,
    compute_first_detection_latency,
    decode_dense_trt,
    decode_tiles_trt,
    preprocess_bgr_to_tensor,
)


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class _FullDenseExportWrapper(nn.Module):
    def __init__(self, model: MobileNetV3SmallStudentDetector):
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor):
        out = self.model(image)
        return out["act_logits"], out["obj_logits"], out["reg_pred"], out["cls_logits"]


class _S2ExportWrapper(nn.Module):
    def __init__(self, model: MobileNetV3SmallStudentDetector):
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor):
        f_fg, f_bg, act_logits = self.model.forward_s2(image)
        act_prob = torch.sigmoid(act_logits)
        return f_fg, f_bg, act_prob


class _P2BlockExportWrapper(nn.Module):
    def __init__(self, model: MobileNetV3SmallStudentDetector):
        super().__init__()
        self.p2_head = model.p2_head

    def forward(self, fg_blocks: torch.Tensor, bg_blocks: torch.Tensor):
        obj, reg, cls = self.p2_head(fg_blocks, bg_blocks)
        return obj, reg, cls


def _export_single_file_onnx(module, dummy_inputs, out_path, input_names, output_names, dynamic_axes=None, opset=17):
    """Export ONNX with legacy TorchScript exporter (dynamo=False) and inline all weights into a single .onnx file."""
    tmp_path = out_path + ".raw.onnx"
    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.6+ defaults to dynamo=True; force legacy stable exporter when supported
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(module, dummy_inputs, tmp_path, **export_kwargs)
    model_proto = onnx.load(tmp_path, load_external_data=True)
    onnx.save_model(model_proto, out_path, save_as_external_data=False)
    for leftover in (tmp_path, tmp_path + ".data", out_path + ".data"):
        if os.path.isfile(leftover):
            os.remove(leftover)
    onnx.checker.check_model(out_path)
    digest = sha256_file(out_path)
    size_mib = round(os.path.getsize(out_path) / (1024.0 * 1024.0), 2)
    print(f"[ONNX OK] {os.path.basename(out_path)} | {size_mib:.2f} MiB | SHA256={digest}", flush=True)
    return {"file": os.path.basename(out_path), "size_mib": size_mib, "sha256": digest}


def export_student_onnx_bundle(ckpt_path: str, out_dir: str, num_classes: int = 5, mid_dim: int = 64, device: str = "cuda"):
    os.makedirs(out_dir, exist_ok=True)
    model = MobileNetV3SmallStudentDetector(
        num_classes=num_classes, mid_dim=mid_dim, out_dim=64, head_dim=128, head_convs=4, pretrained=False
    ).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=True)
    model.eval()

    tot_p = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    p2_p = round(sum(p.numel() for p in model.p2_head.parameters()) / 1e6, 3)
    s2_p = round(tot_p - p2_p, 3)
    print(f"[Export] Loaded student ckpt={ckpt_path} | total={tot_p:.3f}M (S2={s2_p:.3f}M, P2={p2_p:.3f}M)", flush=True)

    dummy_img = torch.randn(1, 3, 768, 1024, device=device)
    dummy_fg = torch.randn(8, 64, 40, 40, device=device)
    dummy_bg = torch.randn(8, 64, 40, 40, device=device)

    assets = {}
    with torch.no_grad():
        p_dense = os.path.join(out_dir, "mnv3_full_dense_1024x768.onnx")
        assets["mnv3_full_dense_1024x768.onnx"] = _export_single_file_onnx(
            _FullDenseExportWrapper(model).eval(),
            dummy_img,
            p_dense,
            input_names=["image"],
            output_names=["act_logits", "obj_logits", "reg_pred", "cls_logits"],
        )

        p_s2 = os.path.join(out_dir, "mnv3_s2_1024x768.onnx")
        assets["mnv3_s2_1024x768.onnx"] = _export_single_file_onnx(
            _S2ExportWrapper(model).eval(),
            dummy_img,
            p_s2,
            input_names=["image"],
            output_names=["F_fg", "F_bg", "act_prob"],
        )

        p_p2 = os.path.join(out_dir, "mnv3_p2_block_dynK_40x40.onnx")
        assets["mnv3_p2_block_dynK_40x40.onnx"] = _export_single_file_onnx(
            _P2BlockExportWrapper(model).eval(),
            (dummy_fg, dummy_bg),
            p_p2,
            input_names=["fg_blocks", "bg_blocks"],
            output_names=["obj_logits", "reg_pred", "cls_logits"],
            dynamic_axes={
                "fg_blocks": {0: "K"},
                "bg_blocks": {0: "K"},
                "obj_logits": {0: "K"},
                "reg_pred": {0: "K"},
                "cls_logits": {0: "K"},
            },
        )
    return model, assets, {"params_total_m": tot_p, "params_s2_m": s2_p, "params_p2_m": p2_p}


def load_manifest_eval_frames(manifest_path: str, val_data_root: str, split_name: str = "eval", img_size=(1024, 768), device: str = "cuda"):
    """Load exact ordered split from split_manifest_full8930.json, remapping image/label paths by stem."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    recs = manifest["splits"][split_name]
    num_classes = int(manifest.get("num_classes", 5))

    # Index all local val images & labels by stem
    img_by_stem = {}
    for ext in ("*.jpg", "*.png", "*.jpeg"):
        for p in glob.glob(os.path.join(val_data_root, "**", ext), recursive=True):
            stem = os.path.splitext(os.path.basename(p))[0]
            img_by_stem[stem] = p
    ann_by_stem = {}
    for p in glob.glob(os.path.join(val_data_root, "**", "*.txt"), recursive=True):
        stem = os.path.splitext(os.path.basename(p))[0]
        ann_by_stem[stem] = p

    tw, th = img_size
    frames = []
    missing = 0
    for rec in recs:
        stem = rec["stem"]
        ip = rec["img"] if os.path.isfile(rec["img"]) else img_by_stem.get(stem, "")
        ap = rec["ann"] if os.path.isfile(rec["ann"]) else ann_by_stem.get(stem, "")
        if not ip or not os.path.isfile(ip):
            missing += 1
            continue
        raw = cv2.imread(ip, cv2.IMREAD_COLOR)
        assert raw is not None, f"Failed to decode image {ip}"
        tensor = preprocess_bgr_to_tensor(raw, img_size=(tw, th), device=device)

        boxes, labels = [], []
        if ap and os.path.isfile(ap):
            with open(ap, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    if cls_id < 0 or cls_id >= num_classes:
                        continue
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1 = max(0.0, (cx - bw / 2.0) * tw)
                    y1 = max(0.0, (cy - bh / 2.0) * th)
                    x2 = min(float(tw), (cx + bw / 2.0) * tw)
                    y2 = min(float(th), (cy + bh / 2.0) * th)
                    if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls_id)

        frames.append({
            "image": tensor,
            "boxes": np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32),
            "labels": np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64),
            "seq_id": rec["seq_id"],
            "stem": stem,
        })
    assert missing == 0, f"Missing {missing}/{len(recs)} images from split '{split_name}' under {val_data_root}"
    print(f"[Data] Preloaded exact split '{split_name}': {len(frames)} frames ({tw}x{th}, num_classes={num_classes})", flush=True)
    return frames, num_classes


def compute_box_parity(dense_eval: dict, sparse_eval: dict, max_examples: int = 25) -> dict:
    """
    Exact per-GT box overlap audit between Dense and Sparse predictions on the exact same GT list.
    Separates class-agnostic and class-aware hits, for BOTH small GT (<= 1024 px^2) and all GT.
    """
    sm = dense_eval["sm_flags"]
    assert np.array_equal(sm, sparse_eval["sm_flags"]), "GT ordering mismatch between dense and sparse!"
    gt_recs = dense_eval["gt_records"]

    def _summarize(d_hits: np.ndarray, s_hits: np.ndarray, mask: np.ndarray):
        idx = np.where(mask)[0]
        dh = d_hits[idx]
        sh = s_hits[idx]
        both = int(np.sum(dh & sh))
        d_only_idx = idx[dh & (~sh)]
        s_only_idx = idx[(~dh) & sh]
        neither = int(np.sum((~dh) & (~sh)))
        return {
            "total_gt": int(len(idx)),
            "dense_hits": int(dh.sum()),
            "sparse_hits": int(sh.sum()),
            "both_hits": both,
            "dense_only_hits": int(len(d_only_idx)),
            "sparse_only_hits": int(len(s_only_idx)),
            "neither_hits": neither,
            "exact_same_gt_set": (len(d_only_idx) == 0 and len(s_only_idx) == 0),
            "jaccard_of_hits": round(both / max(both + len(d_only_idx) + len(s_only_idx), 1), 6),
            "dense_only_examples": [gt_recs[i] for i in d_only_idx[:max_examples]],
            "sparse_only_examples": [gt_recs[i] for i in s_only_idx[:max_examples]],
        }

    all_mask = np.ones_like(sm, dtype=bool)
    return {
        "small_class_agnostic": _summarize(dense_eval["gt_hit_flags"], sparse_eval["gt_hit_flags"], sm),
        "small_class_aware": _summarize(dense_eval["cls_gt_hit_flags"], sparse_eval["cls_gt_hit_flags"], sm),
        "all_class_agnostic": _summarize(dense_eval["gt_hit_flags"], sparse_eval["gt_hit_flags"], all_mask),
        "all_class_aware": _summarize(dense_eval["cls_gt_hit_flags"], sparse_eval["cls_gt_hit_flags"], all_mask),
    }


def _strip_eval_arrays(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("gt_hit_flags", "cls_gt_hit_flags", "sm_flags", "gt_records")}


def bench_dense_group(trt_dense: TRTModule, frames: list, num_classes: int, label: str, tw=1024, th=768, score_thresh=0.30, warmup=30):
    verifier = ObservabilityClosedLoopVerifier(img_w=tw, img_h=th, stride=4, tile_size=32, vis_high=0.45, vis_med=0.30, wakeup_interval=0)
    for i in range(warmup):
        _ = trt_dense({"image": frames[i % len(frames)]["image"]})
    torch.cuda.synchronize()

    e2e_ms, trt_ms, dec_ms, s4_ms, preds = [], [], [], [], []
    prev_seq = None
    for fr in frames:
        if fr["seq_id"] != prev_seq:
            verifier.reset()
            prev_seq = fr["seq_id"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        outs = trt_dense({"image": fr["image"]})
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        bx, sc, lb = decode_dense_trt(outs["obj_logits"], outs["reg_pred"], outs["cls_logits"], score_thresh=score_thresh)
        t2 = time.perf_counter()

        obx, osc, olb, _ = verifier.step(bx, sc, lb, radar_pts=None)
        t3 = time.perf_counter()

        e2e_ms.append((t3 - t0) * 1000.0)
        trt_ms.append((t1 - t0) * 1000.0)
        dec_ms.append((t2 - t1) * 1000.0)
        s4_ms.append((t3 - t2) * 1000.0)
        preds.append({"boxes": obx, "scores": osc, "labels": olb})

    arr = np.array(e2e_ms, dtype=np.float64)
    ev = evaluate_detection_detailed(frames, preds, num_classes=num_classes)
    fdl = compute_first_detection_latency(frames, preds, iou_thr=0.50, small_area_px=1024.0, fps=30.0)
    summary = {
        "mode": label,
        "e2e_mean_ms": round(float(arr.mean()), 2),
        "e2e_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "e2e_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "e2e_max_ms": round(float(arr.max()), 2),
        "stage_trt_mean_ms": round(float(np.mean(trt_ms)), 2),
        "stage_decode_nms_mean_ms": round(float(np.mean(dec_ms)), 2),
        "stage_s4_mean_ms": round(float(np.mean(s4_ms)), 2),
        "k_mean": 48.0,
        "k_p95": 48,
        "k_max": 48,
        "active_tile_pct": 100.0,
        **_strip_eval_arrays(ev),
        **fdl,
    }
    return summary, ev


def bench_sparse_group(
    trt_s2: TRTModule, trt_p2: TRTModule, frames: list, num_classes: int,
    act_thresh: float, label: str, tw=1024, th=768, tile_size=32, halo=4, score_thresh=0.30, warmup=30,
):
    verifier = ObservabilityClosedLoopVerifier(img_w=tw, img_h=th, stride=4, tile_size=tile_size, vis_high=0.45, vis_med=0.30, wakeup_interval=0)
    H4, W4 = th // 4, tw // 4
    n_ty, n_tx = H4 // tile_size, W4 // tile_size
    blk_sz = tile_size + 2 * halo

    for i in range(warmup):
        _ = trt_s2({"image": frames[i % len(frames)]["image"]})
        k_w = [1, 6, 12, 24][i % 4]
        _ = trt_p2({
            "fg_blocks": torch.zeros((k_w, 64, blk_sz, blk_sz), device="cuda"),
            "bg_blocks": torch.zeros((k_w, 64, blk_sz, blk_sz), device="cuda"),
        })
    torch.cuda.synchronize()

    e2e_ms, s2_ms, gather_ms, p2_ms, merge_ms, s4_ms, k_list = [], [], [], [], [], [], []
    preds, act_tiles_list = [], []
    prev_seq = None
    for fr in frames:
        if fr["seq_id"] != prev_seq:
            verifier.reset()
            prev_seq = fr["seq_id"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        s2o = trt_s2({"image": fr["image"]})
        f_fg, f_bg, act_prob = s2o["F_fg"], s2o["F_bg"], s2o["act_prob"]
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        tile_max = F.max_pool2d(act_prob, kernel_size=tile_size, stride=tile_size)[0, 0]
        active = tile_max >= act_thresh
        active_coords = torch.nonzero(active, as_tuple=False)
        K = int(active_coords.shape[0])
        k_list.append(K)

        if K > 0:
            fg_pad = F.pad(f_fg, (halo, halo, halo, halo), mode="replicate")
            bg_pad = F.pad(f_bg, (halo, halo, halo, halo), mode="replicate")
            fg_u = fg_pad[0].unfold(1, blk_sz, tile_size).unfold(2, blk_sz, tile_size)
            bg_u = bg_pad[0].unfold(1, blk_sz, tile_size).unfold(2, blk_sz, tile_size)
            ty_idx, tx_idx = active_coords[:, 0], active_coords[:, 1]
            fg_blks = fg_u[:, ty_idx, tx_idx, :, :].permute(1, 0, 2, 3).contiguous()
            bg_blks = bg_u[:, ty_idx, tx_idx, :, :].permute(1, 0, 2, 3).contiguous()
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        if K > 0:
            p2o = trt_p2({"fg_blocks": fg_blks, "bg_blocks": bg_blks})
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        if K > 0:
            bx, sc, lb = decode_tiles_trt(
                p2o["obj_logits"], p2o["reg_pred"], p2o["cls_logits"],
                active_coords, H4=H4, W4=W4, tile_size=tile_size, halo=halo, stride=4, score_thresh=score_thresh,
            )
        else:
            bx, sc, lb = np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        t4 = time.perf_counter()

        obx, osc, olb, _ = verifier.step(bx, sc, lb, radar_pts=None)
        t5 = time.perf_counter()

        e2e_ms.append((t5 - t0) * 1000.0)
        s2_ms.append((t1 - t0) * 1000.0)
        gather_ms.append((t2 - t1) * 1000.0)
        p2_ms.append((t3 - t2) * 1000.0)
        merge_ms.append((t4 - t3) * 1000.0)
        s4_ms.append((t5 - t4) * 1000.0)
        preds.append({"boxes": obx, "scores": osc, "labels": olb})
        act_tiles_list.append(active.detach().cpu().numpy())

    arr = np.array(e2e_ms, dtype=np.float64)
    ev = evaluate_detection_detailed(frames, preds, active_tiles_list=act_tiles_list, num_classes=num_classes)
    fdl = compute_first_detection_latency(frames, preds, iou_thr=0.50, small_area_px=1024.0, fps=30.0)
    summary = {
        "mode": label,
        "act_thresh": act_thresh,
        "e2e_mean_ms": round(float(arr.mean()), 2),
        "e2e_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "e2e_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "e2e_max_ms": round(float(arr.max()), 2),
        "stage_s2_mean_ms": round(float(np.mean(s2_ms)), 2),
        "stage_gather_mean_ms": round(float(np.mean(gather_ms)), 2),
        "stage_p2_mean_ms": round(float(np.mean(p2_ms)), 2),
        "stage_merge_nms_mean_ms": round(float(np.mean(merge_ms)), 2),
        "stage_s4_mean_ms": round(float(np.mean(s4_ms)), 2),
        "k_mean": round(float(np.mean(k_list)), 2),
        "k_p95": int(np.percentile(k_list, 95)),
        "k_max": int(np.max(k_list)),
        "active_tile_pct": round(float(np.mean(k_list) / (n_ty * n_tx) * 100.0), 2),
        **_strip_eval_arrays(ev),
        **fdl,
    }
    return summary, ev


def write_summary_artifacts(out_dir: str, report: dict):
    json_path = os.path.join(out_dir, "trt_4group_benchmark_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    parity_path = os.path.join(out_dir, "student_box_parity_audit.json")
    with open(parity_path, "w", encoding="utf-8") as f:
        json.dump(report["student_box_parity_trt"], f, indent=2, ensure_ascii=False)

    sha_path = os.path.join(out_dir, "SHA256SUMS.txt")
    with open(sha_path, "w", encoding="utf-8") as f:
        for fn, info in report["student_onnx_assets"].items():
            f.write(f"{info['sha256']}  {fn}\n")

    csv_path = os.path.join(out_dir, "trt_4group_benchmark_summary.csv")
    cols = [
        "mode", "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms",
        "k_mean", "k_p95", "k_max", "active_tile_pct",
        "small_recall", "small_tp", "small_total", "small_recall_class_aware",
        "AP_small", "AP50", "mAP50_95", "fp_per_frame", "small_first_det_delay_mean_frames",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in report["results"]:
            w.writerow({c: r.get(c, "") for c in cols})

    md_path = os.path.join(out_dir, "trt_4group_benchmark_report.md")
    sp_par = report["student_box_parity_trt"]["small_class_agnostic"]
    sp_cls = report["student_box_parity_trt"]["small_class_aware"]
    lines = [
        f"# 同环境 4 组 TensorRT 测速与逐框一致性核对报告",
        "",
        f"- **GPU**：`{report['gpu']}` | **TensorRT**：`{report['trt_version']}` (`{report['precision']}`)",
        f"- **测试集**：`{report['split_name']}`（`{report['n_frames']}` 帧，GPU 预载图像计时，严禁跨卡直接与其它 GPU 口径相减）",
        f"- **学生权重**：`{os.path.basename(report['student_ckpt'])}`（`{report['student_params']['params_total_m']}M` = S2 `{report['student_params']['params_s2_m']}M` + P2 `{report['student_params']['params_p2_m']}M`）",
        "",
        "## 1. 四组同环境端到端实测对比",
        "",
        "| 配置组 | 整帧 Mean | 整帧 P50 | **整帧 P95** | 整帧 P99 | 相对教师稀疏 P95 | 激活块 `K` (`均值/P95/最大`, %) | 小目标召回 (cls-agn) | 小目标召回 (cls-aware) | `AP_small` | FP/帧 | 分段均值 (ms) |",
        "|:---|---:|---:|---:|---:|---:|:---|---:|---:|---:|---:|:---|",
    ]
    t_sp_p95 = report["results"][1]["e2e_p95_ms"]
    for r in report["results"]:
        delta = r["e2e_p95_ms"] - t_sp_p95
        spd = t_sp_p95 / max(r["e2e_p95_ms"], 1e-6)
        if "stage_s2_mean_ms" in r:
            seg = f"S2 {r['stage_s2_mean_ms']} / 取块 {r['stage_gather_mean_ms']} / P2 {r['stage_p2_mean_ms']} / NMS {r['stage_merge_nms_mean_ms']} / S4 {r['stage_s4_mean_ms']}"
        else:
            seg = f"TRT {r['stage_trt_mean_ms']} / NMS {r['stage_decode_nms_mean_ms']} / S4 {r['stage_s4_mean_ms']}"
        lines.append(
            f"| **{r['mode']}** | {r['e2e_mean_ms']:.2f} ms | {r['e2e_p50_ms']:.2f} ms | **{r['e2e_p95_ms']:.2f} ms** | {r['e2e_p99_ms']:.2f} ms "
            f"| {delta:+.2f} ms (`{spd:.2f}×`) | `{r['k_mean']:.2f} / {r['k_p95']} / {r['k_max']}` ({r['active_tile_pct']:.1f}%) "
            f"| **{r['small_recall']*100:.2f}%** (`{r['small_tp']}/{r['small_total']}`) | {r['small_recall_class_aware']*100:.2f}% "
            f"| {r['AP_small']:.4f} | {r['fp_per_frame']:.3f} | {seg} |"
        )

    lines += [
        "",
        "## 2. 学生全图 vs 学生稀疏 (`act_thr=0.85`) 逐 GT 标注框一致性核对",
        "",
        f"- **小目标类无关 (`<=1024 px²`, 共 `{sp_par['total_gt']}` 框)**：Dense 命中 `{sp_par['dense_hits']}`，Sparse 命中 `{sp_par['sparse_hits']}` → **共同命中 `both = {sp_par['both_hits']}`**，仅 Dense 命中 **`dense_only = {sp_par['dense_only_hits']}`**，仅 Sparse 命中 **`sparse_only = {sp_par['sparse_only_hits']}`**，Jaccard = `{sp_par['jaccard_of_hits']}`，是否完全同一批框：`{sp_par['exact_same_gt_set']}`",
        f"- **小目标类感知 (`<=1024 px²`)**：Dense 命中 `{sp_cls['dense_hits']}`，Sparse 命中 `{sp_cls['sparse_hits']}` → `both = {sp_cls['both_hits']}`，`dense_only = {sp_cls['dense_only_hits']}`，`sparse_only = {sp_cls['sparse_only_hits']}`",
        "",
        "## 3. 导出的学生单文件 ONNX 与 SHA256",
        "",
        "| 文件名 | 大小 (MiB) | SHA256 |",
        "|:---|---:|:---|",
    ]
    for fn, info in report["student_onnx_assets"].items():
        lines.append(f"| `{fn}` | {info['size_mib']:.2f} | `{info['sha256']}` |")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Saved] {json_path}\n[Saved] {csv_path}\n[Saved] {md_path}\n[Saved] {parity_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Export MobileNetV3-Small ONNX bundle + Same-Env 4-Group TRT Benchmark + Per-Box Parity Audit")
    ap.add_argument("--student_ckpt", required=True, help="Path to stage2_full_target_met_ep03.pth")
    ap.add_argument("--teacher_onnx_dir", required=True, help="Directory with teacher v0base_*.onnx files")
    ap.add_argument("--manifest", required=True, help="Path to split_manifest_full8930.json")
    ap.add_argument("--val_data_root", required=True, help="Local directory containing extracted SeaDronesSee val images & labels")
    ap.add_argument("--out_dir", required=True, help="Output directory (e.g. Google Drive personal deploy_onnx folder)")
    ap.add_argument("--engine_dir", default="/tmp/cxw_mnv3_bench/trt_engines", help="Temporary directory for TensorRT .engine cache")
    ap.add_argument("--split", default="eval", choices=["eval", "calib", "legacy354"])
    ap.add_argument("--teacher_act_thr", type=float, default=0.60)
    ap.add_argument("--student_act_thr", type=float, default=0.85)
    ap.add_argument("--warmup", type=int, default=30)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.engine_dir, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU is required for TensorRT benchmark"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Same-Environment 4-Group TensorRT Benchmark on {gpu_name} ===", flush=True)

    # 1. Load exact eval split first to confirm num_classes and 412 frames
    frames, num_classes = load_manifest_eval_frames(args.manifest, args.val_data_root, split_name=args.split, img_size=(1024, 768), device="cuda")

    # 2. Export 3 single-file ONNX models for student directly into out_dir
    _, student_onnx_assets, student_params = export_student_onnx_bundle(
        args.student_ckpt, args.out_dir, num_classes=num_classes, mid_dim=64, device="cuda"
    )
    torch.cuda.empty_cache()

    # 3. Build TensorRT engines in temporary engine_dir (will be wiped by runner trap)
    dyn_p2 = {
        "fg_blocks": ((1, 64, 40, 40), (12, 64, 40, 40), (48, 64, 40, 40)),
        "bg_blocks": ((1, 64, 40, 40), (12, 64, 40, 40), (48, 64, 40, 40)),
    }
    t_dense = TRTModule(build_or_load_trt_engine(
        os.path.join(args.teacher_onnx_dir, "v0base_full_dense_1024x768.onnx"),
        os.path.join(args.engine_dir, "teacher_full_dense.engine"), fp16=True,
    ))
    t_s2 = TRTModule(build_or_load_trt_engine(
        os.path.join(args.teacher_onnx_dir, "v0base_s2_1024x768.onnx"),
        os.path.join(args.engine_dir, "teacher_s2.engine"), fp16=True,
    ))
    t_p2 = TRTModule(build_or_load_trt_engine(
        os.path.join(args.teacher_onnx_dir, "v0base_p2_block_dynK_40x40.onnx"),
        os.path.join(args.engine_dir, "teacher_p2_dynK.engine"), fp16=True, dyn_profiles=dyn_p2,
    ))
    s_dense = TRTModule(build_or_load_trt_engine(
        os.path.join(args.out_dir, "mnv3_full_dense_1024x768.onnx"),
        os.path.join(args.engine_dir, "student_full_dense.engine"), fp16=True,
    ))
    s_s2 = TRTModule(build_or_load_trt_engine(
        os.path.join(args.out_dir, "mnv3_s2_1024x768.onnx"),
        os.path.join(args.engine_dir, "student_s2.engine"), fp16=True,
    ))
    s_p2 = TRTModule(build_or_load_trt_engine(
        os.path.join(args.out_dir, "mnv3_p2_block_dynK_40x40.onnx"),
        os.path.join(args.engine_dir, "student_p2_dynK.engine"), fp16=True, dyn_profiles=dyn_p2,
    ))

    # 4. Run 4 side-by-side benchmarks in the EXACT same process
    r_td, ev_td = bench_dense_group(t_dense, frames, num_classes, label="Teacher Dense + S4", warmup=args.warmup)
    r_ts, ev_ts = bench_sparse_group(t_s2, t_p2, frames, num_classes, act_thresh=args.teacher_act_thr, label=f"Teacher Sparse ({args.teacher_act_thr:.2f} + A)", warmup=args.warmup)
    r_sd, ev_sd = bench_dense_group(s_dense, frames, num_classes, label="Student Dense + S4", warmup=args.warmup)
    r_ss, ev_ss = bench_sparse_group(s_s2, s_p2, frames, num_classes, act_thresh=args.student_act_thr, label=f"Student Sparse ({args.student_act_thr:.2f} + A)", warmup=args.warmup)

    results = [r_td, r_ts, r_sd, r_ss]
    t_sp_p95 = r_ts["e2e_p95_ms"]
    s_dn_p95 = r_sd["e2e_p95_ms"]
    for r in results:
        r["p95_speedup_vs_teacher_sparse"] = round(t_sp_p95 / max(r["e2e_p95_ms"], 1e-6), 3)
        r["p95_saved_ms_vs_teacher_sparse"] = round(t_sp_p95 - r["e2e_p95_ms"], 2)
    r_ss["p95_speedup_vs_student_dense"] = round(s_dn_p95 / max(r_ss["e2e_p95_ms"], 1e-6), 3)
    r_ss["p95_saved_ms_vs_student_dense"] = round(s_dn_p95 - r_ss["e2e_p95_ms"], 2)

    student_parity = compute_box_parity(ev_sd, ev_ss)
    teacher_parity = compute_box_parity(ev_td, ev_ts)

    import tensorrt as trt
    prec = "TRT_FP16" if hasattr(trt.BuilderFlag, "FP16") else "TRT11_TF32"
    report = {
        "gpu": gpu_name,
        "trt_version": trt.__version__,
        "precision": prec,
        "timing_scope": f"{gpu_name} TensorRT ({prec}) GPU-preloaded full-frame E2E (same-env 4-group comparison; do NOT mix across GPUs)",
        "split_name": args.split,
        "n_frames": len(frames),
        "resolution": "1024x768",
        "student_ckpt": args.student_ckpt,
        "student_params": student_params,
        "student_onnx_assets": student_onnx_assets,
        "results": results,
        "student_box_parity_trt": student_parity,
        "teacher_box_parity_trt": teacher_parity,
    }
    write_summary_artifacts(args.out_dir, report)

    print("\n=== FINAL 4-GROUP SAME-ENV TENSORRT SUMMARY ===", flush=True)
    for r in results:
        print(
            f"  {r['mode']:26s} | Mean={r['e2e_mean_ms']:5.2f}ms P50={r['e2e_p50_ms']:5.2f}ms "
            f"P95={r['e2e_p95_ms']:5.2f}ms P99={r['e2e_p99_ms']:5.2f}ms "
            f"(vs T-Sp: {r['p95_speedup_vs_teacher_sparse']:.2f}x) | K={r['k_mean']:.2f} ({r['active_tile_pct']:.1f}%) "
            f"| SmRec={r['small_recall']*100:.2f}% ({r['small_tp']}/{r['small_total']}) | FP/f={r['fp_per_frame']:.3f}",
            flush=True,
        )
    sp = student_parity["small_class_agnostic"]
    print(
        f"\n[Student Small Box Parity (cls-agn)] total={sp['total_gt']} | dense={sp['dense_hits']} sparse={sp['sparse_hits']} "
        f"| both={sp['both_hits']} dense_only={sp['dense_only_hits']} sparse_only={sp['sparse_only_hits']} "
        f"| exact_same={sp['exact_same_gt_set']} | Jaccard={sp['jaccard_of_hits']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
