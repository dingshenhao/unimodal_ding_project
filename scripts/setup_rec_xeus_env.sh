#!/usr/bin/env bash
set -euo pipefail

# Prepare an isolated environment for XEUS. This installs the local ESPnet SSL
# fork from third_party/espnet_ssl so the working rec-audio environment remains
# unchanged.
#
# Usage from project root:
#   bash scripts/setup_rec_xeus_env.sh

BASE_ENV="${BASE_ENV:-rec-audio}"
XEUS_ENV="${XEUS_ENV:-rec-xeus}"
PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
WHEELHOUSE="${WHEELHOUSE:-}"
export PYPI_MIRROR

if [[ "${CLEAR_PROXY:-1}" == "1" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load Anaconda/Miniconda first." >&2
  exit 2
fi

if [[ ! -d "third_party/espnet_ssl" ]]; then
  echo "third_party/espnet_ssl not found. Copy the ESPnet SSL fork into this project first." >&2
  exit 3
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$XEUS_ENV"; then
  echo "[xeus] Creating $XEUS_ENV by cloning $BASE_ENV"
  conda create -y -n "$XEUS_ENV" --clone "$BASE_ENV"
else
  echo "[xeus] Environment $XEUS_ENV already exists; reusing it"
fi

conda activate "$XEUS_ENV"

python -m pip config unset global.proxy >/dev/null 2>&1 || true
python -m pip config unset install.proxy >/dev/null 2>&1 || true
if [[ -n "$WHEELHOUSE" ]]; then
  if [[ ! -d "$WHEELHOUSE" ]]; then
    echo "WHEELHOUSE=$WHEELHOUSE does not exist." >&2
    exit 4
  fi
  echo "[xeus] Offline wheelhouse: $WHEELHOUSE"
else
  python -m pip config set global.index-url "$PYPI_MIRROR" >/dev/null
  python -m pip config set global.trusted-host "$(python - <<'PY'
from urllib.parse import urlparse
import os
print(urlparse(os.environ["PYPI_MIRROR"]).hostname or "")
PY
  )" >/dev/null
fi

echo "[xeus] Installing ESPnet SSL dependencies from $PYPI_MIRROR"
if [[ -n "$WHEELHOUSE" ]]; then
  python -m pip install --no-index --find-links "$WHEELHOUSE" -U pip "setuptools<81" wheel
  python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-audio-xeus.txt
else
  python -m pip install -U pip "setuptools<81" wheel -i "$PYPI_MIRROR"
  python -m pip install -i "$PYPI_MIRROR" -r requirements-audio-xeus.txt
fi
python -m pip install -e third_party/espnet_ssl --no-deps

python - <<'PY'
import torch
from espnet2.tasks.ssl import SSLTask
print("[xeus] torch:", torch.__version__, "cuda_build:", torch.version.cuda)
print("[xeus] cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[xeus] gpu:", torch.cuda.get_device_name(0))
print("[xeus] ESPnet SSL import ok:", SSLTask.__name__)
PY

python benchmarks/check_audio_semantic_ready.py --models xeus --include-xeus --require-cuda
echo "[xeus] Done. Run with: conda activate $XEUS_ENV"
