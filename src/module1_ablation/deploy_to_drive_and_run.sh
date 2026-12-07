#!/usr/bin/env bash
# Sync Module 1 ablation suite to /content/drive/MyDrive/seg_benchmark/models/04_ours/m1_ablation/
# and execute Stage A (LaRS 3 variants) + Stage B (WaterScenes RGB vs RGB+Radar5 3 variants)
set -euo pipefail

DRIVE_DST="/content/drive/MyDrive/seg_benchmark/models/04_ours/m1_ablation"
if [ ! -d "/content/drive/MyDrive/seg_benchmark" ]; then
  echo "ERROR: Google Drive is not mounted at /content/drive/MyDrive/seg_benchmark"
  echo "Please run: colab drivemount -s m1-ablation"
  exit 1
fi

mkdir -p "${DRIVE_DST}/repos" "${DRIVE_DST}/weights" "${DRIVE_DST}/results"
cp -f /tmp/m1_ablation/requirements.txt "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/models_m1.py "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/datasets_m1.py "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/metrics_m1.py "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/train_eval_m1.py "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/README.md "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/verify_all_3_variants.py "${DRIVE_DST}/"
cp -f /tmp/m1_ablation/summarize_m1_results.py "${DRIVE_DST}/"
mkdir -p "${DRIVE_DST}/repos/FreqFusion" "${DRIVE_DST}/repos/LRFormer/mmseg/models/backbones"
cp -f /tmp/m1_ablation/repos/FreqFusion/FreqFusion.py "${DRIVE_DST}/repos/FreqFusion/FreqFusion.py"
cp -f /tmp/m1_ablation/repos/LRFormer/mmseg/models/backbones/lrformer.py "${DRIVE_DST}/repos/LRFormer/mmseg/models/backbones/lrformer.py"

cat > "${DRIVE_DST}/install_env.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd /content/drive/MyDrive/seg_benchmark/models/04_ours/m1_ablation && pwd
ENV_DIR="/content/envs/ours_m1_env"
mkdir -p /content/envs
if command -v uv >/dev/null 2>&1; then
  uv venv --clear --system-site-packages --seed "${ENV_DIR}"
else
  python3 -m venv --clear --system-site-packages "${ENV_DIR}"
fi
"${ENV_DIR}/bin/pip" install -q -r requirements.txt
"${ENV_DIR}/bin/python" -c "import torch, timm, transformers; print('ours_m1_env OK:', torch.__version__, torch.cuda.get_device_name(0))"
EOF
chmod +x "${DRIVE_DST}/install_env.sh"

PY="/content/envs/ours_m1_env/bin/python"
MODE="${1:-smoke}"   # smoke | full
EPOCHS="${2:-15}"

cd "${DRIVE_DST}" && pwd
if [ "${MODE}" = "smoke" ]; then
  echo "=== Running SMOKE-TEST across Stage A (LaRS) & Stage B (WaterScenes) ==="
  for v in v0_base v1_freq v2_lrformer; do
    "${PY}" train_eval_m1.py --stage lars --variant "${v}" --smoke-test --out-dir "${DRIVE_DST}"
    "${PY}" train_eval_m1.py --stage waterscenes --variant "${v}" --use-radar --smoke-test --out-dir "${DRIVE_DST}"
  done
else
  echo "=== Running FULL 3-Group Ablation (${EPOCHS} ep) on Stage A (LaRS) + Stage B (WaterScenes RGB vs Radar5) ==="
  for v in v0_base v1_freq v2_lrformer; do
    "${PY}" train_eval_m1.py --stage lars --variant "${v}" --epochs "${EPOCHS}" --batch-size 16 --export-onnx --out-dir "${DRIVE_DST}"
  done
  for v in v0_base v1_freq v2_lrformer; do
    "${PY}" train_eval_m1.py --stage waterscenes --variant "${v}" --epochs 20 --batch-size 8 --out-dir "${DRIVE_DST}"
    "${PY}" train_eval_m1.py --stage waterscenes --variant "${v}" --use-radar --epochs 20 --batch-size 8 --export-onnx --out-dir "${DRIVE_DST}"
  done
fi
"${PY}" summarize_m1_results.py "${DRIVE_DST}/results"
sync
echo "=== DONE: Results saved under ${DRIVE_DST}/results ==="
