#!/usr/bin/env python3
"""
Production End-to-End Frame-by-Frame TensorRT FP16 P95 Benchmark (Jetson Orin & GPU Ready).

Strictly measures TRUE FULL-FRAME E2E P95 (never summing per-module P95s!) on the exact same
video sequence across the 3 target deployment configurations:
  1. Dense + S4 : v0base_full_dense_1024x768.onnx (TRT FP16) -> decode + NMS -> S4 verifier
  2. 0.60 + A   : v0base_s2_1024x768.onnx (TRT FP16) -> tile mask & halo gather ->
                  v0base_p2_block_dynK_40x40.onnx (TRT FP16, dynamic K) -> merge/NMS -> S4
  3. 0.92 + B   : Same full sparse TRT FP16 pipeline WITH S4->S2 position feedback active!

Usage on Jetson Orin (or L4/A100 with tensorrt installed):
  python3 bench_trt_e2e_p95.py \
      --onnx_dir ./deploy_onnx \
      --data_root /path/to/seadronessee_val \
      --out_json ./trt_e2e_p95_report.json
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms

# Ensure s4_observability_verifier is importable from same dir or parent dir
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for cand in [SCRIPT_DIR, os.path.dirname(SCRIPT_DIR), "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop"]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from s4_observability_verifier import ObservabilityClosedLoopVerifier

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_or_load_trt_engine(onnx_path: str, engine_path: str, fp16: bool = True, dyn_profiles=None):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    if os.path.isfile(engine_path):
        print(f"[TRT] Loading cached engine: {engine_path}", flush=True)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    print(f"[TRT] Building FP16={fp16} engine from {os.path.basename(onnx_path)} ...", flush=True)
    builder = trt.Builder(logger)
    exp_flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    net_flags = (1 << int(exp_flag)) if exp_flag is not None else 0
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GiB
    if fp16:
        fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
        if fp16_flag is not None and getattr(builder, "platform_has_fast_fp16", True):
            config.set_flag(fp16_flag)
            print("[TRT] Enabled BuilderFlag.FP16 (mixed-precision FP16)", flush=True)
        elif hasattr(trt.BuilderFlag, "TF32"):
            config.set_flag(trt.BuilderFlag.TF32)
            print("[TRT] TRT 11+ detected (no legacy BuilderFlag.FP16); enabled BuilderFlag.TF32", flush=True)

    if dyn_profiles:
        profile = builder.create_optimization_profile()
        for name, (mn, opt, mx) in dyn_profiles.items():
            profile.set_shape(name, mn, opt, mx)
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None, f"Failed to build TRT engine for {onnx_path}"
    with open(engine_path, "wb") as f:
        f.write(serialized)
    with trt.Runtime(logger) as runtime:
        return runtime.deserialize_cuda_engine(serialized)


class TRTModule:
    """Zero-copy PyTorch CUDA tensor wrapper around TensorRT 10 execute_async_v3."""
    def __init__(self, engine):
        import tensorrt as trt

        self.trt = trt
        self.engine = engine
        self.context = engine.create_execution_context()
        self.input_names = []
        self.output_names = []
        self.dtypes = {}
        trt_to_torch = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT64: torch.int64,
            trt.DataType.BOOL: torch.bool,
        }
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            self.dtypes[name] = trt_to_torch.get(engine.get_tensor_dtype(name), torch.float32)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        self._out_cache = {}  # shape_key -> dict[name, Tensor]
        self._stream = torch.cuda.Stream()

    def __call__(self, inputs: dict, stream=None) -> dict:
        if stream is None:
            stream = self._stream
        shape_key = []
        in_tensors = {}
        for name in self.input_names:
            t = inputs[name]
            if t.dtype != self.dtypes[name]:
                t = t.to(self.dtypes[name])
            if not t.is_contiguous():
                t = t.contiguous()
            self.context.set_input_shape(name, tuple(t.shape))
            self.context.set_tensor_address(name, int(t.data_ptr()))
            in_tensors[name] = t
            shape_key.append(tuple(t.shape))
        shape_key = tuple(shape_key)

        outs = self._out_cache.get(shape_key)
        if outs is None:
            outs = {}
            for name in self.output_names:
                oshape = tuple(self.context.get_tensor_shape(name))
                outs[name] = torch.empty(oshape, dtype=self.dtypes[name], device="cuda")
            self._out_cache[shape_key] = outs

        for name, t in outs.items():
            self.context.set_tensor_address(name, int(t.data_ptr()))

        ok = self.context.execute_async_v3(stream.cuda_stream)
        assert ok, "TRT execute_async_v3 failed"
        stream.synchronize()
        return outs


def decode_dense_trt(obj_logits, reg_pred, cls_logits, stride=4, score_thresh=0.30, nms_iou=0.50, topk=100):
    obj_p = torch.sigmoid(obj_logits[0, 0])
    cls_p = torch.sigmoid(cls_logits[0])
    H4, W4 = obj_p.shape
    cls_sc, cls_id = cls_p.max(dim=0)
    score_map = torch.sqrt((obj_p * cls_sc).clamp_min(1e-8))
    ys, xs = torch.where(score_map >= score_thresh)
    if ys.numel() == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    sc = score_map[ys, xs]
    lb = cls_id[ys, xs]
    ltrb = reg_pred[0, :, ys, xs].t() * float(stride)
    cx = (xs.float() + 0.5) * float(stride)
    cy = (ys.float() + 0.5) * float(stride)
    x1 = (cx - ltrb[:, 0]).clamp(0.0, float(W4 * stride))
    y1 = (cy - ltrb[:, 1]).clamp(0.0, float(H4 * stride))
    x2 = (cx + ltrb[:, 2]).clamp(0.0, float(W4 * stride))
    y2 = (cy + ltrb[:, 3]).clamp(0.0, float(H4 * stride))
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)
    valid = (x2 - x1 >= 2.0) & (y2 - y1 >= 2.0)
    boxes, sc, lb = boxes[valid], sc[valid], lb[valid]
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    if sc.numel() > 500:
        sc, idx = sc.topk(500)
        boxes, lb = boxes[idx], lb[idx]
    keep = nms(boxes, sc, nms_iou)[:topk]
    return boxes[keep].cpu().numpy(), sc[keep].cpu().numpy(), lb[keep].cpu().numpy()


def decode_tiles_trt(obj_b, reg_b, cls_b, active_coords, H4=192, W4=256, tile_size=32, halo=4, stride=4, score_thresh=0.30, nms_iou=0.50, topk=100):
    """Crop halo -> decode ONLY core tile cells -> global coordinate merge + NMS (exact parity with PyTorch)."""
    obj_c = obj_b[:, :, halo:halo + tile_size, halo:halo + tile_size]
    reg_c = reg_b[:, :, halo:halo + tile_size, halo:halo + tile_size]
    cls_c = cls_b[:, :, halo:halo + tile_size, halo:halo + tile_size]

    obj_p = torch.sigmoid(obj_c[:, 0])          # [K, T, T]
    cls_p = torch.sigmoid(cls_c)                # [K, C, T, T]
    cls_sc, cls_id = cls_p.max(dim=1)           # [K, T, T]
    score_map = torch.sqrt((obj_p * cls_sc).clamp_min(1e-8))

    ks, ly, lx = torch.where(score_map >= score_thresh)
    if ks.numel() == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    ty = active_coords[ks, 0]
    tx = active_coords[ks, 1]
    gy = ty * tile_size + ly
    gx = tx * tile_size + lx
    in_b = (gy < H4) & (gx < W4)
    ks, ly, lx, gy, gx = ks[in_b], ly[in_b], lx[in_b], gy[in_b], gx[in_b]

    sc = score_map[ks, ly, lx]
    lb = cls_id[ks, ly, lx]
    ltrb = reg_c[ks, :, ly, lx] * float(stride)  # [N, 4]
    cx = (gx.float() + 0.5) * float(stride)
    cy = (gy.float() + 0.5) * float(stride)
    x1 = (cx - ltrb[:, 0]).clamp(0.0, float(W4 * stride))
    y1 = (cy - ltrb[:, 1]).clamp(0.0, float(H4 * stride))
    x2 = (cx + ltrb[:, 2]).clamp(0.0, float(W4 * stride))
    y2 = (cy + ltrb[:, 3]).clamp(0.0, float(H4 * stride))
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)
    valid = (x2 - x1 >= 2.0) & (y2 - y1 >= 2.0)
    boxes, sc, lb = boxes[valid], sc[valid], lb[valid]
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    if sc.numel() > 500:
        sc, idx = sc.topk(500)
        boxes, lb = boxes[idx], lb[idx]
    keep = nms(boxes, sc, nms_iou)[:topk]
    return boxes[keep].cpu().numpy(), sc[keep].cpu().numpy(), lb[keep].cpu().numpy()


def load_val_frames(data_root: str, max_val: int = 355, img_size=(1024, 768)):
    imgs = sorted(glob.glob(os.path.join(data_root, "**", "images", "val", "**", "*.jpg"), recursive=True))
    if not imgs:
        imgs = sorted(glob.glob(os.path.join(data_root, "**", "*.jpg"), recursive=True))
    assert imgs, f"No images found under {data_root}"

    recs = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        m = re.findall(r"\d+", stem)
        fid = int(m[-1]) if m else 0
        recs.append({"img": p, "ann": lp if os.path.isfile(lp) else "", "fid": fid, "stem": stem, "seq_id": "seq0"})
    recs.sort(key=lambda r: (r["fid"], r["stem"]))
    seq_idx = 0
    for i, r in enumerate(recs):
        if i > 0 and abs(r["fid"] - recs[i - 1]["fid"]) > 5:
            seq_idx += 1
        r["seq_id"] = f"sds_{seq_idx:04d}"
    by_seq = defaultdict(list)
    for r in recs:
        by_seq[r["seq_id"]].append(r)
    long_clips = sorted(by_seq.values(), key=lambda c: -len(c))
    va_seq = []
    for clip in long_clips:
        if max_val and len(va_seq) + len(clip) > max_val and len(va_seq) >= min(150, max_val):
            break
        va_seq.extend(clip)
    if max_val and len(va_seq) > max_val:
        va_seq = va_seq[:max_val]

    tw, th = img_size
    frames = []
    for rec in va_seq:
        raw = cv2.imread(rec["img"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(cv2.resize(raw, (tw, th), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous().cuda()
        boxes = []
        if rec["ann"]:
            with open(rec["ann"], "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1, y1 = max(0.0, (cx - bw / 2.0) * tw), max(0.0, (cy - bh / 2.0) * th)
                    x2, y2 = min(float(tw), (cx + bw / 2.0) * tw), min(float(th), (cy + bh / 2.0) * th)
                    if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                        boxes.append([x1, y1, x2, y2])
        frames.append({
            "image": tensor,
            "boxes": np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32),
            "seq_id": rec["seq_id"],
            "stem": rec["stem"],
        })
    return frames


def eval_recall(frames, preds, iou_thr=0.5, small_area_px=1024.0):
    tp = fp = fn = sm_tp = sm_fn = 0
    for fr, pr in zip(frames, preds):
        gb, pb = fr["boxes"], pr["boxes"]
        is_sm = ((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]) < small_area_px) if len(gb) else np.zeros((0,), dtype=bool)
        if len(gb) == 0:
            fp += len(pb)
            continue
        if len(pb) == 0:
            fn += len(gb)
            sm_fn += int(is_sm.sum())
            continue
        ix1 = np.maximum(gb[:, None, 0], pb[None, :, 0])
        iy1 = np.maximum(gb[:, None, 1], pb[None, :, 1])
        ix2 = np.minimum(gb[:, None, 2], pb[None, :, 2])
        iy2 = np.minimum(gb[:, None, 3], pb[None, :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        ga = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
        pa = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])
        iou = inter / np.maximum(ga[:, None] + pa[None, :] - inter, 1e-6)
        matched_g, matched_p = set(), set()
        for flat in np.argsort(-iou.ravel()):
            gi, pi = divmod(int(flat), len(pb))
            if iou[gi, pi] < iou_thr:
                break
            if gi not in matched_g and pi not in matched_p:
                matched_g.add(gi)
                matched_p.add(pi)
        tp += len(matched_g)
        fp += len(pb) - len(matched_p)
        fn += len(gb) - len(matched_g)
        for gi in range(len(gb)):
            if is_sm[gi]:
                if gi in matched_g:
                    sm_tp += 1
                else:
                    sm_fn += 1
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    sm_rec = sm_tp / max(sm_tp + sm_fn, 1)
    return {"recall": round(rec, 4), "small_recall": round(sm_rec, 4), "precision": round(prec, 4), "f1": round(f1, 4)}


def run_dense_e2e(trt_dense, frames, tw=1024, th=768, warmup=30):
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

        bx, sc, lb = decode_dense_trt(outs["obj_logits"], outs["reg_pred"], outs["cls_logits"], score_thresh=0.30)
        t2 = time.perf_counter()

        obx, osc, olb, _ = verifier.step(bx, sc, lb, radar_pts=None)
        t3 = time.perf_counter()

        e2e_ms.append((t3 - t0) * 1000.0)
        trt_ms.append((t1 - t0) * 1000.0)
        dec_ms.append((t2 - t1) * 1000.0)
        s4_ms.append((t3 - t2) * 1000.0)
        preds.append({"boxes": obx, "scores": osc, "labels": olb})

    arr = np.array(e2e_ms, dtype=np.float64)
    acc = eval_recall(frames, preds)
    return {
        "mode": "Dense + S4",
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
        "active_tile_pct": 100.0,
        **acc,
    }


def run_sparse_e2e(trt_s2, trt_p2, frames, act_thresh: float, use_pos_fb: bool, label: str, wakeup_interval: int = 0, tw=1024, th=768, tile_size=32, halo=4, warmup=30):
    verifier = ObservabilityClosedLoopVerifier(img_w=tw, img_h=th, stride=4, tile_size=tile_size, vis_high=0.45, vis_med=0.30, wakeup_interval=wakeup_interval)
    H4, W4 = th // 4, tw // 4
    n_ty, n_tx = H4 // tile_size, W4 // tile_size

    # Warmup S2 + dynamic P2 across several K values
    for i in range(warmup):
        s2o = trt_s2({"image": frames[i % len(frames)]["image"]})
        k_w = [1, 8, 12, 16][i % 4]
        _ = trt_p2({"fg_blocks": torch.zeros((k_w, 64, 40, 40), device="cuda"), "bg_blocks": torch.zeros((k_w, 64, 40, 40), device="cuda")})
    torch.cuda.synchronize()

    e2e_ms, s2_ms, gather_ms, p2_ms, merge_ms, s4_ms, k_list, preds = [], [], [], [], [], [], [], []
    prev_seq = None
    for fr in frames:
        if fr["seq_id"] != prev_seq:
            verifier.reset()
            prev_seq = fr["seq_id"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1. S2 TRT FP16
        s2o = trt_s2({"image": fr["image"]})
        f_fg, f_bg, act_prob = s2o["F_fg"], s2o["F_bg"], s2o["act_prob"]
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # 2. Active tile mask + PosFB injection + optional periodic wakeup + GPU vectorized unfold gather
        do_wakeup = verifier.should_full_wakeup() if wakeup_interval > 0 else False
        if do_wakeup:
            active = torch.ones((n_ty, n_tx), dtype=torch.bool, device=f_fg.device)
        else:
            tile_max = F.max_pool2d(act_prob, kernel_size=tile_size, stride=tile_size)[0, 0]  # [n_ty, n_tx]
            active = tile_max >= act_thresh
            if use_pos_fb:
                fb_mask = verifier.get_feedback_tile_mask(f_fg.device)
                if fb_mask is not None:
                    active = active | fb_mask

        active_coords = torch.nonzero(active, as_tuple=False)  # [K, 2] (ty, tx)
        K = int(active_coords.shape[0])
        k_list.append(K)

        if K > 0:
            fg_pad = F.pad(f_fg, (halo, halo, halo, halo), mode="replicate")
            bg_pad = F.pad(f_bg, (halo, halo, halo, halo), mode="replicate")
            blk_sz = tile_size + 2 * halo
            # Unfold [1, C, n_ty, n_tx, blk_sz, blk_sz] -> index by active_coords directly on GPU!
            fg_u = fg_pad[0].unfold(1, blk_sz, tile_size).unfold(2, blk_sz, tile_size)  # [C, n_ty, n_tx, 40, 40]
            bg_u = bg_pad[0].unfold(1, blk_sz, tile_size).unfold(2, blk_sz, tile_size)
            ty_idx, tx_idx = active_coords[:, 0], active_coords[:, 1]
            fg_blks = fg_u[:, ty_idx, tx_idx, :, :].permute(1, 0, 2, 3).contiguous()   # [K, C, 40, 40]
            bg_blks = bg_u[:, ty_idx, tx_idx, :, :].permute(1, 0, 2, 3).contiguous()
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        # 3. Dynamic-K P2 Block TRT FP16
        if K > 0:
            p2o = trt_p2({"fg_blocks": fg_blks, "bg_blocks": bg_blks})
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        # 4. Tile scatter/merge + NMS
        if K > 0:
            bx, sc, lb = decode_tiles_trt(
                p2o["obj_logits"], p2o["reg_pred"], p2o["cls_logits"],
                active_coords, tile_size=tile_size, halo=halo, stride=4, score_thresh=0.30,
            )
        else:
            bx, sc, lb = np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        t4 = time.perf_counter()

        # 5. S4 temporal verifier & state update
        obx, osc, olb, _ = verifier.step(bx, sc, lb, radar_pts=None)
        t5 = time.perf_counter()

        e2e_ms.append((t5 - t0) * 1000.0)
        s2_ms.append((t1 - t0) * 1000.0)
        gather_ms.append((t2 - t1) * 1000.0)
        p2_ms.append((t3 - t2) * 1000.0)
        merge_ms.append((t4 - t3) * 1000.0)
        s4_ms.append((t5 - t4) * 1000.0)
        preds.append({"boxes": obx, "scores": osc, "labels": olb})

    arr = np.array(e2e_ms, dtype=np.float64)
    acc = eval_recall(frames, preds)
    return {
        "mode": label,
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
        "active_tile_pct": round(float(np.mean(k_list) / (n_ty * n_tx) * 100.0), 2),
        **acc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx_dir", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--engine_dir", default="/tmp/trt_engines")
    ap.add_argument("--out_json", default="./trt_e2e_p95_report.json")
    ap.add_argument("--max_val", type=int, default=355)
    args = ap.parse_args()

    os.makedirs(args.engine_dir, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== True Full-Frame TensorRT FP16 E2E Benchmark on {gpu_name} ===", flush=True)

    frames = load_val_frames(args.data_root, max_val=args.max_val, img_size=(1024, 768))
    print(f"[Data] Preloaded {len(frames)} sequential frames (1024x768) onto GPU", flush=True)

    eng_dense = build_or_load_trt_engine(
        os.path.join(args.onnx_dir, "v0base_full_dense_1024x768.onnx"),
        os.path.join(args.engine_dir, "v0base_full_dense_1024x768_fp16.engine"),
        fp16=True,
    )
    eng_s2 = build_or_load_trt_engine(
        os.path.join(args.onnx_dir, "v0base_s2_1024x768.onnx"),
        os.path.join(args.engine_dir, "v0base_s2_1024x768_fp16.engine"),
        fp16=True,
    )
    eng_p2 = build_or_load_trt_engine(
        os.path.join(args.onnx_dir, "v0base_p2_block_dynK_40x40.onnx"),
        os.path.join(args.engine_dir, "v0base_p2_block_dynK_40x40_fp16.engine"),
        fp16=True,
        dyn_profiles={
            "fg_blocks": ((1, 64, 40, 40), (12, 64, 40, 40), (48, 64, 40, 40)),
            "bg_blocks": ((1, 64, 40, 40), (12, 64, 40, 40), (48, 64, 40, 40)),
        },
    )

    trt_dense = TRTModule(eng_dense)
    trt_s2 = TRTModule(eng_s2)
    trt_p2 = TRTModule(eng_p2)

    results = [
        run_dense_e2e(trt_dense, frames),
        run_sparse_e2e(trt_s2, trt_p2, frames, act_thresh=0.60, use_pos_fb=False, wakeup_interval=0, label="0.60 + A (Sparse NoFB)"),
        run_sparse_e2e(trt_s2, trt_p2, frames, act_thresh=0.92, use_pos_fb=True, wakeup_interval=0, label="0.92 + B (Sparse PosFB)"),
        run_sparse_e2e(trt_s2, trt_p2, frames, act_thresh=0.92, use_pos_fb=True, wakeup_interval=30, label="0.92 + D (PosFB+Wk30)"),
    ]

    dense_p95 = results[0]["e2e_p95_ms"]
    for r in results:
        r["p95_speedup_vs_dense"] = round(dense_p95 / max(r["e2e_p95_ms"], 1e-6), 3)
        r["p95_saved_ms_vs_dense"] = round(dense_p95 - r["e2e_p95_ms"], 2)

    import tensorrt as trt
    prec_label = "TRT_FP16" if hasattr(trt.BuilderFlag, "FP16") else "TRT11_TF32"
    out = {"gpu": gpu_name, "trt_version": trt.__version__, "n_frames": len(frames), "resolution": "1024x768", "precision": prec_label, "results": results}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n=== TRUE FULL-FRAME TENSORRT FP16 E2E SUMMARY ===", flush=True)
    for r in results:
        print(
            f"  {r['mode']:24s} | E2E Mean={r['e2e_mean_ms']:5.2f}ms P50={r['e2e_p50_ms']:5.2f}ms P95={r['e2e_p95_ms']:5.2f}ms "
            f"(Δ{r['p95_saved_ms_vs_dense']:+5.2f}ms, {r['p95_speedup_vs_dense']:.2f}x) "
            f"| K={r['k_mean']:.1f} (p95={r['k_p95']}, {r['active_tile_pct']:.1f}%) "
            f"| Rec={r['recall']:.4f} SmRec={r['small_recall']:.4f} F1={r['f1']:.4f}",
            flush=True,
        )
    print(f"SAVED -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
