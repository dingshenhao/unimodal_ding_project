#!/usr/bin/env bash
set -euo pipefail

# Run the two audio semantic models that need isolated environments:
#   - wavlm_large: rec-audio-wavlm with torch >= 2.6
#   - xeus: rec-xeus with ESPnet SSL support
#
# Usage from project root after running both setup scripts:
#   bash scripts/run_remaining_audio_models.sh

WAVLM_ENV="${WAVLM_ENV:-rec-audio-wavlm}"
XEUS_ENV="${XEUS_ENV:-rec-xeus}"
WAVLM_RUN="${WAVLM_RUN:-audio_finetune_wavlm_torch26}"
XEUS_RUN="${XEUS_RUN:-audio_finetune_xeus}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-20}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-50}"

if [[ "${CLEAR_PROXY:-1}" == "1" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load Anaconda/Miniconda first." >&2
  exit 2
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

echo "[remaining-audio] Running wavlm_large in $WAVLM_ENV"
conda activate "$WAVLM_ENV"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models wavlm_large --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --run-name "$WAVLM_RUN"

echo "[remaining-audio] Running xeus in $XEUS_ENV"
conda activate "$XEUS_ENV"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models xeus --include-xeus --enable-xeus --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --run-name "$XEUS_RUN" --require-env "$XEUS_ENV"

echo "[remaining-audio] Done."
