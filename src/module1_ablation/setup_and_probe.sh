#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/m1_ablation/repos /content/envs

echo "=== [1/3] GPU & Python check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 --version

echo "=== [2/3] Create isolated venv /content/envs/ours_m1_env ==="
ENV_DIR="/content/envs/ours_m1_env"
if [ ! -x "${ENV_DIR}/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --clear --system-site-packages --seed "${ENV_DIR}"
  else
    python3 -m venv --clear --system-site-packages "${ENV_DIR}"
  fi
fi
"${ENV_DIR}/bin/pip" install -q -r /tmp/m1_ablation/requirements.txt

echo "=== [3/3] Clone official FreqFusion (TPAMI 2024) & LRFormer (TPAMI 2025) ==="
if [ ! -d /tmp/m1_ablation/repos/FreqFusion ]; then
  git clone --depth 1 https://github.com/Linwei-Chen/FreqFusion.git /tmp/m1_ablation/repos/FreqFusion
fi
if [ ! -d /tmp/m1_ablation/repos/LRFormer ]; then
  git clone --depth 1 https://github.com/yuhuan-wu/LRFormer.git /tmp/m1_ablation/repos/LRFormer
fi

echo "--- FreqFusion tree (depth 2) ---"
find /tmp/m1_ablation/repos/FreqFusion -maxdepth 2 -not -path '*/.*' | sort
echo "--- LRFormer tree (depth 3) ---"
find /tmp/m1_ablation/repos/LRFormer -maxdepth 3 -not -path '*/.*' | sort

"${ENV_DIR}/bin/python" -c "import torch, timm, transformers; print('OK torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0), 'timm:', timm.__version__, 'transformers:', transformers.__version__)"
