#!/usr/bin/env python3
"""
Lightweight Zero-Data Anti-Regression Sanity Test Suite.

Runs in a few seconds on CPU (no external datasets, no large checkpoints, no TensorRT required)
to verify core mathematical & algorithmic invariants of the locked v0_base closed-loop prototype:
  1. Locked YAML configuration integrity
  2. Exact mathematical equivalence between Dense P2 head and Dynamic-K Block-Sparse Unfold P2 head
  3. Exact decoding parity between decode_dense_trt and decode_tiles_trt
  4. S4 ObservabilityClosedLoopVerifier 4-state decision rules, independent queue aging, and M_act feedback
  5. First-detection latency & preprocessing helpers in bench_trt_e2e_p95.py
  6. SHA256 asset verification CLI roundtrip
  7. Full V0BaseClosedLoopDetector forward & forward_block_sparse (when `transformers` is installed)
"""
import os
import sys
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CLOSEDLOOP = os.path.join(REPO_ROOT, "src", "closedloop_p2_s4")
if SRC_CLOSEDLOOP not in sys.path:
    sys.path.insert(0, SRC_CLOSEDLOOP)

from p2_block_detector import (
    ConfidenceRadarGate,
    FarSegSoftModulation,
    P2DecoupledHead,
    V0BaseClosedLoopDetector,
)
from s4_observability_verifier import ObservabilityClosedLoopVerifier
from bench_trt_e2e_p95 import (
    compute_first_detection_latency,
    decode_dense_trt,
    decode_tiles_trt,
    eval_recall,
    preprocess_bgr_to_tensor,
)


def test_locked_config_integrity():
    cfg_path = os.path.join(REPO_ROOT, "configs", "locked_prototype_v0base.yaml")
    assert os.path.isfile(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["model"]["backbone"] == "v0_base"
    assert cfg["input"]["width"] == 1024
    assert cfg["input"]["height"] == 768
    assert cfg["sparse_tiling"]["tile_size"] == 32
    assert cfg["sparse_tiling"]["halo"] == 4
    assert cfg["sparse_tiling"]["n_total_tiles"] == 48

    default_mode = cfg["operating_modes"]["default_normal"]
    assert default_mode["id"] == "0.60_A"
    assert default_mode["act_thresh"] == pytest.approx(0.60)
    assert default_mode["use_pos_feedback"] is False
    assert default_mode["wakeup_interval"] == 0


def test_farseg_and_radar_gate_shapes():
    torch.manual_seed(0)
    fg = torch.randn(1, 64, 48, 64)
    bg = torch.randn(1, 64, 48, 64)
    radar5 = torch.zeros(1, 5, 48, 64)
    radar5[:, 3, 10:20, 10:20] = 1.0  # valid mask
    radar5[:, 4, 10:20, 10:20] = 0.8  # confidence

    gate = ConfidenceRadarGate(dim=64).eval()
    mod = FarSegSoftModulation(dim=64).eval()
    with torch.no_grad():
        fg_r = gate(fg, radar5)
        # Outside valid mask, radar gate must leave foreground strictly unchanged!
        assert torch.allclose(fg_r[:, :, 0:10, :], fg[:, :, 0:10, :], atol=1e-6)
        out = mod(fg_r, bg)
    assert out.shape == fg.shape
    assert torch.isfinite(out).all()


def test_p2_unfold_block_sparse_exact_equivalence():
    """
    With 4x 3x3 convolutions (receptive field radius = 4) and halo = 4, running P2DecoupledHead
    on interior active blocks extracted via pad+unfold MUST be mathematically identical to
    running P2DecoupledHead densely over the full H4 x W4 feature map!
    """
    torch.manual_seed(42)
    tile_size, halo = 32, 4
    H4, W4 = 192, 256  # 6 x 8 = 48 tiles (exact 1024x768 P2 feature resolution)
    blk = tile_size + 2 * halo

    head = P2DecoupledHead(in_dim=64, head_dim=32, num_classes=5, num_convs=4).eval()
    f_fg = torch.randn(1, 64, H4, W4)
    f_bg = torch.randn(1, 64, H4, W4)

    with torch.no_grad():
        obj_dense, reg_dense, cls_dense = head(f_fg, f_bg)

        # Select interior tiles (ty in [1..4], tx in [1..6]) where halo=4 stays strictly inside image
        active_coords = torch.tensor([[1, 1], [2, 3], [4, 6]], dtype=torch.long)
        fg_pad = F.pad(f_fg, (halo, halo, halo, halo), mode="replicate")
        bg_pad = F.pad(f_bg, (halo, halo, halo, halo), mode="replicate")
        fg_u = fg_pad[0].unfold(1, blk, tile_size).unfold(2, blk, tile_size)
        bg_u = bg_pad[0].unfold(1, blk, tile_size).unfold(2, blk, tile_size)
        ty, tx = active_coords[:, 0], active_coords[:, 1]
        fg_blks = fg_u[:, ty, tx, :, :].permute(1, 0, 2, 3).contiguous()
        bg_blks = bg_u[:, ty, tx, :, :].permute(1, 0, 2, 3).contiguous()
        assert fg_blks.shape == (3, 64, 40, 40)

        obj_b, reg_b, cls_b = head(fg_blks, bg_blks)
        obj_c = obj_b[:, :, halo:-halo, halo:-halo]
        reg_c = reg_b[:, :, halo:-halo, halo:-halo]
        cls_c = cls_b[:, :, halo:-halo, halo:-halo]

        for k, (ti_y, ti_x) in enumerate(active_coords.tolist()):
            y0, y1 = ti_y * tile_size, (ti_y + 1) * tile_size
            x0, x1 = ti_x * tile_size, (ti_x + 1) * tile_size
            assert torch.allclose(obj_c[k], obj_dense[0, :, y0:y1, x0:x1], atol=1e-4)
            assert torch.allclose(reg_c[k], reg_dense[0, :, y0:y1, x0:x1], atol=1e-4)
            assert torch.allclose(cls_c[k], cls_dense[0, :, y0:y1, x0:x1], atol=1e-4)


def test_decode_dense_vs_tiles_trt_exact_parity():
    """Inject known peaks into 2 active tiles and confirm decode_dense_trt == decode_tiles_trt."""
    tile_size, halo = 32, 4
    H4, W4 = 192, 256
    obj_d = torch.full((1, 1, H4, W4), -10.0)
    reg_d = torch.full((1, 4, H4, W4), 3.0)
    cls_d = torch.full((1, 5, H4, W4), -10.0)

    # Peak 1 inside tile (1, 2) -> global (gy=40, gx=70)
    obj_d[0, 0, 40, 70] = 3.0
    cls_d[0, 2, 40, 70] = 2.5
    reg_d[0, :, 40, 70] = torch.tensor([2.0, 2.0, 3.0, 3.0])

    # Peak 2 inside tile (4, 5) -> global (gy=140, gx=175)
    obj_d[0, 0, 140, 175] = 4.0
    cls_d[0, 0, 140, 175] = 3.5
    reg_d[0, :, 140, 175] = torch.tensor([1.5, 1.5, 2.5, 2.5])

    bx_d, sc_d, lb_d = decode_dense_trt(obj_d, reg_d, cls_d, stride=4, score_thresh=0.30)
    assert len(bx_d) == 2

    active_coords = torch.tensor([[1, 2], [4, 5]], dtype=torch.long)
    blk = tile_size + 2 * halo
    obj_b = torch.full((2, 1, blk, blk), -10.0)
    reg_b = torch.full((2, 4, blk, blk), 3.0)
    cls_b = torch.full((2, 5, blk, blk), -10.0)

    # Local coords + halo offset
    obj_b[0, 0, halo + (40 - 32), halo + (70 - 64)] = 3.0
    cls_b[0, 2, halo + (40 - 32), halo + (70 - 64)] = 2.5
    reg_b[0, :, halo + (40 - 32), halo + (70 - 64)] = torch.tensor([2.0, 2.0, 3.0, 3.0])

    obj_b[1, 0, halo + (140 - 128), halo + (175 - 160)] = 4.0
    cls_b[1, 0, halo + (140 - 128), halo + (175 - 160)] = 3.5
    reg_b[1, :, halo + (140 - 128), halo + (175 - 160)] = torch.tensor([1.5, 1.5, 2.5, 2.5])

    bx_t, sc_t, lb_t = decode_tiles_trt(obj_b, reg_b, cls_b, active_coords, H4=H4, W4=W4, tile_size=tile_size, halo=halo)
    assert np.allclose(bx_d, bx_t, atol=1e-5)
    assert np.allclose(sc_d, sc_t, atol=1e-5)
    assert np.array_equal(lb_d, lb_t)


def test_s4_four_state_machine_and_feedback_queue():
    v = ObservabilityClosedLoopVerifier(
        img_w=1024, img_h=768, stride=4, tile_size=32,
        vis_high=0.45, vis_med=0.30, temp_high=0.55, radar_obs_high=0.55,
        max_misses=2, confirm_hits=2, wakeup_interval=30,
    )
    assert v.Gh == 6 and v.Gw == 8
    assert v.should_full_wakeup() is True  # frame_idx == 0

    # State 1: High-observability near boat + matched radar echo -> phys_confirmed
    boat_box = np.array([[480.0, 600.0, 560.0, 660.0]], dtype=np.float32)
    radar_match = np.array([[520.0, 630.0, 1.2, 2.5, 30.0], [525.0, 632.0, 1.1, 2.4, 28.0]], dtype=np.float32)
    ob, os_, ol, cnt = v.step(boat_box, np.array([0.50]), np.array([1]), radar_pts=radar_match)
    assert cnt["state1_phys"] == 1 and len(ob) == 1

    # State 2: High-observability covered unmatched glare (weak vis + weak temp) -> rejected
    v.reset()
    glare_box = np.array([[480.0, 600.0, 560.0, 660.0]], dtype=np.float32)
    far_radar = np.array([[100.0, 100.0, 0.5, 0.2, 20.0]], dtype=np.float32)  # covered, unmatched
    ob, _, _, cnt = v.step(glare_box, np.array([0.35]), np.array([1]), radar_pts=far_radar)
    assert cnt["state2_reject"] == 1 and len(ob) == 0

    # State 3: Vision-only / low-observability high-visual small buoy -> retained + projects into M_act feedback mask
    v.reset()
    buoy_box = np.array([[300.0, 180.0, 320.0, 200.0]], dtype=np.float32)
    ob, _, _, cnt = v.step(buoy_box, np.array([0.70]), np.array([2]), radar_pts=None)
    assert cnt["state3_weak"] == 1 and len(ob) == 1
    fb_mask = v.get_feedback_tile_mask(torch.device("cpu"))
    assert fb_mask.shape == (6, 8)
    assert fb_mask[1, 2].item() is True  # tile covering (300..320, 180..200)

    # State 4: Gray-zone candidate -> buffered, survives 1 missed frame (empty S3), promoted on fresh hit, evicted after max_misses+1
    v.reset()
    gray_box = np.array([[400.0, 260.0, 420.0, 280.0]], dtype=np.float32)
    ob1, _, _, cnt1 = v.step(gray_box, np.array([0.36]), np.array([3]), radar_pts=None)
    assert cnt1["state4_buf"] == 1 and len(ob1) == 0 and len(v.tracks) == 1

    # Frame 2: S3 produces NO boxes -> buffered track stays alive and keeps projecting into M_act
    ob2, _, _, _ = v.step(np.zeros((0, 4), dtype=np.float32), np.zeros((0,)), np.zeros((0,), dtype=np.int64), radar_pts=None)
    assert len(ob2) == 0 and len(v.tracks) == 1 and v.tracks[0]["misses"] == 1
    assert v.get_feedback_tile_mask(torch.device("cpu")).any().item() is True

    # Frame 3: Fresh observation hits -> promoted from buffered to weak_echo output!
    ob3, _, _, cnt3 = v.step(gray_box, np.array([0.38]), np.array([3]), radar_pts=None)
    assert len(ob3) == 1 and cnt3["state3_weak"] == 1

    # Frames 4..6: 3 consecutive empty frames (> max_misses=2) -> evicted cleanly
    for _ in range(3):
        v.step(np.zeros((0, 4), dtype=np.float32), np.zeros((0,)), np.zeros((0,), dtype=np.int64), radar_pts=None)
    assert len(v.tracks) == 0


def test_first_detection_latency_and_preprocess():
    # Verify preprocess helper on CPU
    dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    t = preprocess_bgr_to_tensor(dummy_bgr, img_size=(1024, 768), device="cpu")
    assert t.shape == (1, 3, 768, 1024)
    assert t.dtype == torch.float32

    # Build a synthetic 4-frame sequence with 3 GT tracks:
    #   Track A (large boat): born f=0, detected immediately at f=0 -> delay = 0
    #   Track B (small buoy, 20x20=400<1024): born f=0, detected at f=2 -> delay = 2
    #   Track C (small missed debris): born f=1, never detected
    boat = np.array([100.0, 100.0, 200.0, 180.0], dtype=np.float32)
    buoy = np.array([500.0, 300.0, 520.0, 320.0], dtype=np.float32)
    miss = np.array([800.0, 200.0, 815.0, 215.0], dtype=np.float32)

    frames = [
        {"seq_id": "s0", "boxes": np.stack([boat, buoy])},
        {"seq_id": "s0", "boxes": np.stack([boat + 2, buoy + 1, miss])},
        {"seq_id": "s0", "boxes": np.stack([boat + 4, buoy + 2, miss])},
        {"seq_id": "s0", "boxes": np.stack([boat + 6, buoy + 3])},
    ]
    preds = [
        {"boxes": np.stack([boat])},
        {"boxes": np.stack([boat + 2])},
        {"boxes": np.stack([boat + 4, buoy + 2])},
        {"boxes": np.stack([boat + 6, buoy + 3])},
    ]

    fdl = compute_first_detection_latency(frames, preds, fps=25.0)
    assert fdl["n_gt_tracks"] == 3
    assert fdl["n_detected_tracks"] == 2
    assert fdl["first_det_delay_mean_frames"] == pytest.approx(1.0)
    assert fdl["first_det_delay_mean_ms"] == pytest.approx(40.0)
    assert fdl["small_n_gt_tracks"] == 2
    assert fdl["small_first_det_delay_mean_frames"] == pytest.approx(2.0)

    metrics = eval_recall(frames, preds, has_gt=True, fps=25.0)
    assert metrics["recall"] == pytest.approx(6 / 10, abs=1e-4)
    assert metrics["small_recall"] == pytest.approx(2 / 6, abs=1e-4)


def test_verify_assets_sha256_roundtrip(tmp_path):
    script = os.path.join(REPO_ROOT, "scripts", "verify_assets_sha256.py")
    deploy_dir = tmp_path / "deploy_onnx"
    deploy_dir.mkdir()
    for name in [
        "v0base_full_dense_1024x768.onnx",
        "v0base_s2_1024x768.onnx",
        "v0base_p2_block_dynK_40x40.onnx",
    ]:
        (deploy_dir / name).write_bytes(f"dummy-content-{name}".encode("utf-8"))

    manifest = tmp_path / "assets_sha256.json"
    r_gen = subprocess.run(
        [sys.executable, script, "--generate", "--deploy_dir", str(deploy_dir), "--out_file", str(manifest)],
        capture_output=True, text=True, check=True,
    )
    assert manifest.is_file()
    assert "Saved SHA256 manifest" in r_gen.stdout

    r_ok = subprocess.run(
        [sys.executable, script, "--verify", "--deploy_dir", str(deploy_dir), "--manifest", str(manifest)],
        capture_output=True, text=True, check=True,
    )
    assert "3 checked, 0 failed." in r_ok.stdout

    # Tamper one file -> verify must catch it with exit code 1
    (deploy_dir / "v0base_s2_1024x768.onnx").write_bytes(b"corrupted-transfer")
    r_bad = subprocess.run(
        [sys.executable, script, "--verify", "--deploy_dir", str(deploy_dir), "--manifest", str(manifest)],
        capture_output=True, text=True,
    )
    assert r_bad.returncode == 1
    assert "[FAIL] v0base_s2_1024x768.onnx" in r_bad.stdout


def test_compute_box_parity_detects_swapped_hits():
    """Verify per-GT box parity distinguishes identical hit sets from swapped-box ties."""
    s2_dir = os.path.join(REPO_ROOT, "src", "s2_distillation")
    if s2_dir not in sys.path:
        sys.path.insert(0, s2_dir)
    from eval_metrics import evaluate_detection_detailed

    # Use standalone parity logic via lightweight import check
    # Build 1 frame with 3 small GT boxes
    b0 = np.array([10.0, 10.0, 30.0, 30.0], dtype=np.float32)
    b1 = np.array([100.0, 100.0, 120.0, 120.0], dtype=np.float32)
    b2 = np.array([200.0, 200.0, 220.0, 220.0], dtype=np.float32)
    gt = [{"boxes": np.stack([b0, b1, b2]), "labels": np.array([0, 0, 0]), "stem": "f0", "seq_id": "s0"}]

    # Dense hits b0 & b1 (2 hits); Sparse hits b0 & b2 (ALSO 2 hits -> total recall tied, NOT same boxes!)
    pr_dense = [{"boxes": np.stack([b0, b1]), "scores": np.array([0.9, 0.8]), "labels": np.array([0, 0])}]
    pr_sparse = [{"boxes": np.stack([b0, b2]), "scores": np.array([0.9, 0.8]), "labels": np.array([0, 0])}]
    ev_d = evaluate_detection_detailed(gt, pr_dense, num_classes=5)
    ev_s = evaluate_detection_detailed(gt, pr_sparse, num_classes=5)

    # Inline check mirroring export_and_bench_mnv3_trt.compute_box_parity (without requiring timm/onnx)
    sm = ev_d["sm_flags"]
    dh = ev_d["gt_hit_flags"][sm]
    sh = ev_s["gt_hit_flags"][sm]
    assert int(dh.sum()) == 2 and int(sh.sum()) == 2
    assert int(np.sum(dh & sh)) == 1
    assert int(np.sum(dh & (~sh))) == 1
    assert int(np.sum((~dh) & sh)) == 1


def test_full_v0base_detector_forward_if_transformers_installed():
    pytest.importorskip("transformers")
    model = V0BaseClosedLoopDetector(num_classes=5, pretrained=False, use_radar_gate=False).eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        dense_out = model(x)
        sparse_out = model.forward_block_sparse(x, act_thresh=0.60, tile_size=32, halo=4)
    assert dense_out["F_fg"].shape == (1, 64, 64, 64)
    assert sparse_out["n_total_tiles"] == 4
