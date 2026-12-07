#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/exp1_closedloop /content/envs

echo "=== [1/3] GPU Check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== [2/3] Create /content/envs/exp1_env ==="
ENV_DIR="/content/envs/exp1_env"
if [ ! -x "${ENV_DIR}/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --clear --system-site-packages --seed "${ENV_DIR}"
  else
    python3 -m venv --clear --system-site-packages "${ENV_DIR}"
  fi
fi
"${ENV_DIR}/bin/pip" install -q transformers timm opencv-python-headless scipy pandas tqdm matplotlib Pillow zstandard

echo "=== [3/3] Synthetic Mathematical Equivalence & Block-Sparse L4 Speedup Sanity Check (1024x768) ==="
"${ENV_DIR}/bin/python" - << 'PY'
import sys, time, torch
sys.path.insert(0, "/tmp/exp1_closedloop")
from p2_block_detector import V0BaseClosedLoopDetector, decode_dense_predictions

device = torch.device("cuda")
model = V0BaseClosedLoopDetector(num_classes=5, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False).to(device).eval()
params_m = sum(p.numel() for p in model.parameters()) / 1e6
x = torch.randn(1, 3, 768, 1024, device=device)
r = torch.zeros(1, 5, 768, 1024, device=device)

# Equivalence check: full dense vs force_full=True block-sparse
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
    d = model(x, r)
    b1, s1, _ = decode_dense_predictions(d, score_thresh=0.05)
    sp_all = model.forward_block_sparse(x, r, tile_size=16, halo=4, force_full=True, score_thresh=0.05)
print(f"Params={params_m:.2f}M | Equivalence check (1024x768, P2=192x256): Dense={len(b1)} boxes vs Sparse(100%)={len(sp_all['boxes'])} boxes", flush=True)

# Speedup sweep across active tile ratios (10%, 20%, 35%, 100%)
Gh, Gw = (768 // 4) // 16, (1024 // 4) // 16  # 12 x 16 = 192 tiles
def bench(fn, iters=60):
    for _ in range(15):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    import numpy as np
    return float(np.mean(ts)), float(np.percentile(ts, 95))

m_d, p95_d = bench(lambda: decode_dense_predictions(model(x, r), score_thresh=0.30))
print(f"  [Dense Full-Frame P2 (100%)]   mean={m_d:.2f}ms  p95={p95_d:.2f}ms  (1.00x)", flush=True)

for pct in [0.10, 0.20, 0.35]:
    k_tiles = max(1, int(Gh * Gw * pct))
    fb = torch.zeros((Gh, Gw), dtype=torch.bool, device=device)
    fb.view(-1)[:k_tiles] = True
    m_s, p95_s = bench(lambda: model.forward_block_sparse(x, r, act_thresh=2.0, tile_size=16, halo=4, feedback_tile_mask=fb, score_thresh=0.30))
    print(f"  [Block-Sparse P2 ({int(pct*100):2d}% tiles)] mean={m_s:.2f}ms  p95={p95_s:.2f}ms  ({m_d/m_s:.2f}x speedup, -{m_d-m_s:.2f}ms)", flush=True)
PY
