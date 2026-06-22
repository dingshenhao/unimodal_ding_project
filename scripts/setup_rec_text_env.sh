#!/usr/bin/env bash
set -euo pipefail

# Create a clean text-finetune environment from the existing recognition env.
# Usage:
#   bash scripts/setup_rec_text_env.sh
# Optional overrides:
#   TEXT_ENV=rec-text PYTHON_VERSION=3.10 CUDA_TAG=cu121 bash scripts/setup_rec_text_env.sh
#   CLONE_BASE=1 BASE_ENV=recognition TEXT_ENV=rec-text CUDA_TAG=cu121 bash scripts/setup_rec_text_env.sh
#   CUDA_TAG=cu118 bash scripts/setup_rec_text_env.sh

BASE_ENV="${BASE_ENV:-recognition}"
TEXT_ENV="${TEXT_ENV:-rec-text}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CLONE_BASE="${CLONE_BASE:-0}"
CUDA_TAG="${CUDA_TAG:-cu121}"

PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
# Lab machines often cannot reach download.pytorch.org directly. Use the
# Tsinghua PyTorch wheel mirror by default; override TORCH_INDEX if needed.
TORCH_FIND_LINKS="${TORCH_FIND_LINKS:-https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/${CUDA_TAG}/}"
export PYPI_MIRROR TORCH_FIND_LINKS

if [[ "${CLEAR_PROXY:-1}" == "1" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
fi

TORCH_VERSION_CU121="${TORCH_VERSION_CU121:-2.4.1}"
TORCH_VERSION_CU118="${TORCH_VERSION_CU118:-2.4.1}"

if [[ "$CUDA_TAG" == "cu121" ]]; then
  TORCH_VERSION="$TORCH_VERSION_CU121"
elif [[ "$CUDA_TAG" == "cu118" ]]; then
  TORCH_VERSION="$TORCH_VERSION_CU118"
else
  echo "Unsupported CUDA_TAG=$CUDA_TAG. Use cu121 or cu118." >&2
  exit 2
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load Anaconda/Miniconda first." >&2
  exit 2
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$TEXT_ENV"; then
  if [[ "$CLONE_BASE" == "1" ]]; then
    echo "[rec-text] Creating $TEXT_ENV by cloning $BASE_ENV"
    conda create -y -n "$TEXT_ENV" --clone "$BASE_ENV"
  else
    echo "[rec-text] Creating clean $TEXT_ENV with Python $PYTHON_VERSION"
    conda create -y -n "$TEXT_ENV" "python=${PYTHON_VERSION}" pip
  fi
else
  echo "[rec-text] Environment $TEXT_ENV already exists; reusing it"
fi

conda activate "$TEXT_ENV"

if [[ "${CLEAR_PROXY:-1}" == "1" ]]; then
  python -m pip config unset global.proxy >/dev/null 2>&1 || true
  python -m pip config unset install.proxy >/dev/null 2>&1 || true
fi

echo "[rec-text] Python: $(python -V)"
PY_MM="$(python - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"
if [[ "$PY_MM" != "3.10" && "$PY_MM" != "3.11" && "$PY_MM" != "3.12" ]]; then
  echo "[rec-text] Python $PY_MM is not supported by torch $TORCH_VERSION wheels. Remove and recreate $TEXT_ENV with Python 3.10." >&2
  exit 3
fi

echo "[rec-text] Installing PyTorch $TORCH_VERSION+$CUDA_TAG from $TORCH_FIND_LINKS"
python -m pip uninstall -y torch torchvision torchaudio || true
python -m pip install \
  --no-index \
  --find-links "$TORCH_FIND_LINKS" \
  --trusted-host "$(python - <<'PY'
from urllib.parse import urlparse
import os
print(urlparse(os.environ.get("TORCH_FIND_LINKS", "")).hostname or "")
PY
)" \
  "torch==${TORCH_VERSION}+${CUDA_TAG}" \
  "torchvision==0.19.1+${CUDA_TAG}" \
  "torchaudio==${TORCH_VERSION}+${CUDA_TAG}"

echo "[rec-text] Installing text finetune dependencies from $PYPI_MIRROR"
python -m pip install -r requirements-text-finetune.txt -i "$PYPI_MIRROR" --trusted-host "$(python - <<'PY'
from urllib.parse import urlparse
import os
print(urlparse(os.environ.get("PYPI_MIRROR", "")).hostname or "")
PY
)"

python - <<'PY'
import torch
print("[rec-text] torch:", torch.__version__)
print("[rec-text] torch cuda build:", torch.version.cuda)
print("[rec-text] cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[rec-text] gpu:", torch.cuda.get_device_name(0))
PY

echo "[rec-text] Done. Activate with: conda activate $TEXT_ENV"
