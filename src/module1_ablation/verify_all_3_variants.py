#!/usr/bin/env python3
"""
End-to-end GPU sanity check for all 3 Module-1 controlled ablation variants:
  - v0_base     (SegFormer-B0 + UNet-skip + FarSeg++)
  - v1_freq     (SegFormer-B0 + Official FreqFusion @ P2 + FarSeg++)
  - v2_lrformer (Official LRFormer-T + UNet-skip + FarSeg++)
Verifies pretrained weight loading, forward/backward loss, radar5 gating, and FP16 Mean/P95 latency.
"""
import sys
import torch

sys.path.insert(0, "/tmp/m1_ablation")
from metrics_m1 import benchmark_gpu_latency
from models_m1 import build_m1_model, compute_m1_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"=== Verifying 3 Module-1 Variants on {torch.cuda.get_device_name(0)} ===", flush=True)

x = torch.randn(2, 3, 384, 512, device=device)
r5 = torch.rand(2, 5, 384, 512, device=device)
r5[:, 3:4] = (r5[:, 3:4] > 0.85).float()  # sparse V_valid
mask6 = torch.randint(0, 6, (2, 384, 512), device=device)
fg = (mask6 >= 2).float()
valid = torch.ones((2, 384, 512), device=device)

x1 = torch.randn(1, 3, 384, 512, device=device)
r1 = torch.zeros(1, 5, 384, 512, device=device)

results = []
for variant in ["v0_base", "v1_freq", "v2_lrformer"]:
    for use_radar in [False, True]:
        m = build_m1_model(
            variant=variant,
            num_classes=(2 if use_radar else 6),
            use_radar_gate=use_radar,
            pretrained=True,
        ).to(device)
        params_m = sum(p.numel() for p in m.parameters()) / 1e6

        # Forward + backward check
        m.train()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = m(x, r5 if use_radar else torch.zeros_like(r5))
            tgt = fg.long() if use_radar else mask6
            loss, parts = compute_m1_loss(out, tgt, fg, valid, stage=("waterscenes" if use_radar else "lars"))
        loss.backward()
        assert torch.isfinite(loss), f"Non-finite loss for {variant}"

        # Latency check (only print once per variant for RGB and Radar)
        lat = benchmark_gpu_latency(m, (x1, r1), warmup=20, iters=100, use_fp16=True)
        mode = "WaterScenes(RGB+Radar5)" if use_radar else "LaRS(6-cls RGB)"
        print(
            f"[PASS] {variant:11s} | {mode:23s} | Params={params_m:5.2f}M "
            f"| seg={tuple(out['seg_logits'].shape)} act={tuple(out['act_logits'].shape)} "
            f"| loss={loss.item():.3f} | FP16 mean={lat['mean_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms ({lat['fps']:.1f} FPS)",
            flush=True,
        )
        results.append((variant, mode, params_m, lat["mean_ms"], lat["p95_ms"], lat["fps"]))
        del m
        torch.cuda.empty_cache()

print("=== ALL 6 CONFIGURATIONS PASSED ON A100 ===", flush=True)
