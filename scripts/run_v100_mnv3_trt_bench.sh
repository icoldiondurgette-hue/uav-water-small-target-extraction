#!/usr/bin/env bash
# Zero-Junk V100 Deployment Export + Per-Box Parity + Same-Env 4-Group TensorRT FP16 Benchmark
# - Persistent reusable Python venv: /data/cxw/venv (for future V100 training & eval)
# - All temporary files (412 eval images, TRT .engine cache, staging) strictly under /tmp/cxw_mnv3_bench
#   and GUARANTEED deleted on exit via `trap`.
# - Final deliverables (3 single-file ONNX + SHA256 + 4-group JSON/CSV/MD + box parity audit)
#   uploaded directly to personal Google Drive folder:
#     gdrive:seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3/deploy_onnx/
set -euo pipefail

export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:17890}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:17890}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

VENV_DIR="/data/cxw/venv"
WORKDIR="/tmp/cxw_mnv3_bench"
RCLONE_BIN="${HOME}/.local/bin/rclone"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRIVE_TEACHER_ONNX="gdrive:seg_benchmark/models/04_ours/exp1_closedloop/deploy_onnx"
DRIVE_EXP2B="gdrive:seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3"
DRIVE_OUT="${DRIVE_EXP2B}/deploy_onnx"
DRIVE_SDS_TAR="gdrive:seg_benchmark/datasets_raw/03_self_vision_only/seadronessee/SeaDronesSee_ODv2_YOLO.tar.zst"

cleanup() {
  echo "[Cleanup] Removing temporary workspace ${WORKDIR} ..."
  rm -rf "${WORKDIR}"
  echo "[Cleanup] Done. Zero temporary junk left on server."
}
trap cleanup EXIT

mkdir -p "${WORKDIR}/teacher_onnx" "${WORKDIR}/student_in" "${WORKDIR}/sds_val" "${WORKDIR}/deliverables" "${WORKDIR}/trt_engines"

# 1. Create or reuse persistent /data/cxw/venv (V100 Volta sm_70 -> PyTorch cu124 + TensorRT 10.x FP16)
if [ ! -x "${VENV_DIR}/bin/pip" ]; then
  echo "[Env] Creating reusable V100 venv at ${VENV_DIR} (no sudo required) ..."
  rm -rf "${VENV_DIR}"
  if ! python3 -m venv "${VENV_DIR}" 2>/dev/null; then
    python3 -m venv --without-pip "${VENV_DIR}"
    curl -fsSL https://bootstrap.pypa.io/get-pip.py | "${VENV_DIR}/bin/python"
  fi
fi
source "${VENV_DIR}/bin/activate"

python -c "import torch, timm, onnx, tensorrt, cv2, zstandard, scipy, yaml, pandas" 2>/dev/null || {
  echo "[Env] Installing V100-compatible PyTorch 2.6.0 (cu124, sm_70) + TensorRT 10.x via DIRECT China mirror (--no-cache-dir) ..."
  env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
    pip install --no-cache-dir --timeout 60 --retries 10 \
      torch==2.6.0 torchvision==0.21.0 \
      "tensorrt>=10.0,<11.0" timm onnx onnxscript opencv-python-headless scipy pyyaml pandas zstandard transformers \
      -i https://pypi.tuna.tsinghua.edu.cn/simple
}

echo "[Env] Python: $(python --version) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
python -c "import torch, tensorrt as trt; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'TensorRT:', trt.__version__)"

# 2. Pull required model inputs (~55 MB total) via rclone (never hits FUSE D-state lock)
echo "[Drive] Fetching teacher ONNX bundle & student locked checkpoint + split manifest ..."
"${RCLONE_BIN}" copy "${DRIVE_TEACHER_ONNX}" "${WORKDIR}/teacher_onnx" \
  --include "v0base_*.onnx" --transfers 4 --stats-one-line -v

"${RCLONE_BIN}" copy "${DRIVE_EXP2B}" "${WORKDIR}/student_in" \
  --include "**/stage2_full_target_met_ep03.pth" \
  --include "stage2_full_target_met_ep03.pth" \
  --include "**/split_manifest_full8930.json" \
  --include "split_manifest_full8930.json" \
  --transfers 4 --stats-one-line -v

STUDENT_CKPT="$(find "${WORKDIR}/student_in" -name 'stage2_full_target_met_ep03.pth' | head -n 1)"
MANIFEST_JSON="$(find "${WORKDIR}/student_in" -name 'split_manifest_full8930.json' | head -n 1)"
if [ -z "${STUDENT_CKPT}" ] || [ -z "${MANIFEST_JSON}" ]; then
  echo "[ERROR] Could not locate stage2_full_target_met_ep03.pth or split_manifest_full8930.json under ${DRIVE_EXP2B}"
  exit 1
fi
echo "[Inputs] STUDENT_CKPT=${STUDENT_CKPT}"
echo "[Inputs] MANIFEST_JSON=${MANIFEST_JSON}"

# 3. Fetch compact 248.59 MiB eval412_bundle.tar (412 eval images + 412 labels) into /tmp
echo "[Drive] Fetching compact eval412_bundle.tar (248.59 MiB) into ${WORKDIR} ..."
"${RCLONE_BIN}" copy "${DRIVE_EXP2B}/eval412_bundle.tar" "${WORKDIR}" --stats 15s --stats-one-line -v
tar -xf "${WORKDIR}/eval412_bundle.tar" -C "${WORKDIR}/sds_val"
rm -f "${WORKDIR}/eval412_bundle.tar"
echo "[Extract] Ready: $(ls "${WORKDIR}/sds_val/images" | wc -l) images, $(ls "${WORKDIR}/sds_val/labels" | wc -l) labels"

# 4. Export 3 student single-file ONNX models + run same-env 4-group TensorRT FP16 benchmark + box parity audit
python "${REPO_ROOT}/src/s2_distillation/export_and_bench_mnv3_trt.py" \
  --student_ckpt "${STUDENT_CKPT}" \
  --teacher_onnx_dir "${WORKDIR}/teacher_onnx" \
  --manifest "${MANIFEST_JSON}" \
  --val_data_root "${WORKDIR}/sds_val" \
  --out_dir "${WORKDIR}/deliverables" \
  --engine_dir "${WORKDIR}/trt_engines" \
  --split eval \
  --teacher_act_thr 0.60 \
  --student_act_thr 0.85

# 5. Upload all deliverables directly to personal Google Drive folder
echo "[Drive] Uploading ONNX bundle & reports -> ${DRIVE_OUT} ..."
"${RCLONE_BIN}" copy "${WORKDIR}/deliverables" "${DRIVE_OUT}" --transfers 4 -v

echo ""
echo "================ UPLOADED REPORT ================"
cat "${WORKDIR}/deliverables/trt_4group_benchmark_report.md"
echo "================================================="
echo "[DONE] All artifacts uploaded to ${DRIVE_OUT}"
