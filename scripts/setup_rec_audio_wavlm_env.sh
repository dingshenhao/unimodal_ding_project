#!/usr/bin/env bash
set -euo pipefail

# Prepare an isolated environment for WavLM. WavLM local .bin weights require
# torch >= 2.6 in recent Transformers, so this script keeps the working
# rec-audio environment untouched.
#
# Usage from project root:
#   bash scripts/setup_rec_audio_wavlm_env.sh

BASE_ENV="${BASE_ENV:-rec-audio}"
WAVLM_ENV="${WAVLM_ENV:-rec-audio-wavlm}"
CUDA_TAG="${CUDA_TAG:-cu118}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.21.0}"
PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_FIND_LINKS="${TORCH_FIND_LINKS:-https://mirrors.aliyun.com/pytorch-wheels/${CUDA_TAG}}"
WHEELHOUSE="${WHEELHOUSE:-}"
export PYPI_MIRROR TORCH_FIND_LINKS

if [[ "${CLEAR_PROXY:-1}" == "1" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load Anaconda/Miniconda first." >&2
  exit 2
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$WAVLM_ENV"; then
  echo "[wavlm] Creating $WAVLM_ENV by cloning $BASE_ENV"
  conda create -y -n "$WAVLM_ENV" --clone "$BASE_ENV"
else
  echo "[wavlm] Environment $WAVLM_ENV already exists; reusing it"
fi

conda activate "$WAVLM_ENV"

python -m pip config unset global.proxy >/dev/null 2>&1 || true
python -m pip config unset install.proxy >/dev/null 2>&1 || true
if [[ -n "$WHEELHOUSE" ]]; then
  if [[ ! -d "$WHEELHOUSE" ]]; then
    echo "WHEELHOUSE=$WHEELHOUSE does not exist." >&2
    exit 4
  fi
  echo "[wavlm] Offline wheelhouse: $WHEELHOUSE"
else
  python -m pip config set global.index-url "$PYPI_MIRROR" >/dev/null
  python -m pip config set global.trusted-host "$(python - <<'PY'
from urllib.parse import urlparse
import os
print(urlparse(os.environ["PYPI_MIRROR"]).hostname or "")
PY
  )" >/dev/null
fi

echo "[wavlm] Installing torch ${TORCH_VERSION}+${CUDA_TAG} from $TORCH_FIND_LINKS"
python -m pip uninstall -y torch torchvision torchaudio >/dev/null 2>&1 || true
if [[ -n "$WHEELHOUSE" ]]; then
  python -m pip install --no-index --find-links "$WHEELHOUSE" "torch==${TORCH_VERSION}+${CUDA_TAG}" "torchvision==${TORCHVISION_VERSION}+${CUDA_TAG}" "torchaudio==${TORCH_VERSION}+${CUDA_TAG}"
  python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-audio-wavlm.txt
else
  python -m pip install -i "$PYPI_MIRROR" --find-links "$TORCH_FIND_LINKS" "torch==${TORCH_VERSION}+${CUDA_TAG}" "torchvision==${TORCHVISION_VERSION}+${CUDA_TAG}" "torchaudio==${TORCH_VERSION}+${CUDA_TAG}"
  python -m pip install -U -r requirements-audio-wavlm.txt -i "$PYPI_MIRROR"
fi

python - <<'PY'
import torch
from transformers import AutoFeatureExtractor, AutoModel
print("[wavlm] torch:", torch.__version__, "cuda_build:", torch.version.cuda)
print("[wavlm] cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[wavlm] gpu:", torch.cuda.get_device_name(0))
major, minor = [int(x) for x in torch.__version__.split("+", 1)[0].split(".")[:2]]
if (major, minor) < (2, 6):
    raise SystemExit("torch must be >= 2.6 for WavLM .bin loading")
print("[wavlm] imports ok")
PY

python benchmarks/check_audio_semantic_ready.py --models wavlm_large --require-cuda
echo "[wavlm] Done. Run with: conda activate $WAVLM_ENV"
