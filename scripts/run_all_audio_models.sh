#!/usr/bin/env bash
set -euo pipefail

# Run the robust audio semantic fine-tuning jobs from the project root, using
# isolated conda environments where required. All paths below are relative to
# this repository after the initial cd.

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE_ENV="${BASE_ENV:-rec-audio}"
WAVLM_ENV="${WAVLM_ENV:-rec-audio-wavlm}"
XEUS_ENV="${XEUS_ENV:-rec-xeus}"
RUN_PREFIX="${RUN_PREFIX:-audio_finetune_all}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-20}"
OMNI_MAX_AUDIO_SECONDS="${OMNI_MAX_AUDIO_SECONDS:-8}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-50}"
FOLDS="${FOLDS:-5}"
SEED="${SEED:-42}"
FOLD_SPLIT_FILE="${FOLD_SPLIT_FILE:-}"
COMPLETE_TASK_SUBSET="${COMPLETE_TASK_SUBSET:-0}"
INCLUDE_EXPERIMENTAL="${INCLUDE_EXPERIMENTAL:-0}"
PACK_AFTER="${PACK_AFTER:-1}"
PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYPI_MIRROR HF_ENDPOINT TOKENIZERS_PARALLELISM=false TRANSFORMERS_NO_ADVISORY_WARNINGS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1

if [[ "${OFFLINE:-1}" == "1" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi

if [[ "${CLEAR_PROXY:-1}" == "1" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load Anaconda/Miniconda first." >&2
  exit 2
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

run_audio_job() {
  local env_name="$1"
  local run_name="$2"
  shift 2
  local log_dir="benchmarks/results/audio_finetune/${run_name}"
  mkdir -p "$log_dir"
  echo "[all-audio] env=${env_name} run=${run_name}"
  conda activate "$env_name"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" 2>&1 | tee "${log_dir}/run.log"
}

BASELINE_RUN="${BASELINE_RUN:-${RUN_PREFIX}_wav2vec2_${RUN_STAMP}}"
WAVLM_RUN="${WAVLM_RUN:-${RUN_PREFIX}_wavlm_${RUN_STAMP}}"
XEUS_RUN="${XEUS_RUN:-${RUN_PREFIX}_xeus_${RUN_STAMP}}"
OMNI_RUN="${OMNI_RUN:-${RUN_PREFIX}_experimental_omni_${RUN_STAMP}}"
FOLD_ARGS=()
if [[ -n "$FOLD_SPLIT_FILE" ]]; then
  FOLD_ARGS=(--fold-split-file "$FOLD_SPLIT_FILE")
fi
SUBSET_ARGS=()
if [[ "$COMPLETE_TASK_SUBSET" == "1" ]]; then
  SUBSET_ARGS=(--complete-task-subset)
fi

run_audio_job "$BASE_ENV" "$BASELINE_RUN" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models baseline_wav2vec2_base_960h --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" "${FOLD_ARGS[@]}" "${SUBSET_ARGS[@]}" --seed "$SEED" --run-name "$BASELINE_RUN" --require-env "$BASE_ENV"
run_audio_job "$WAVLM_ENV" "$WAVLM_RUN" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models wavlm_large --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" "${FOLD_ARGS[@]}" "${SUBSET_ARGS[@]}" --seed "$SEED" --run-name "$WAVLM_RUN" --require-env "$WAVLM_ENV"
run_audio_job "$XEUS_ENV" "$XEUS_RUN" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models xeus --include-xeus --enable-xeus --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" "${FOLD_ARGS[@]}" "${SUBSET_ARGS[@]}" --seed "$SEED" --run-name "$XEUS_RUN" --require-env "$XEUS_ENV"

PACK_ARGS=(--audio-only --include-failed --audio-run "$BASELINE_RUN" --audio-run "$WAVLM_RUN" --audio-run "$XEUS_RUN")
if [[ "$INCLUDE_EXPERIMENTAL" == "1" ]]; then
  run_audio_job "$BASE_ENV" "$OMNI_RUN" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --include-omni --models lco_embedding_omni_3b lco_embedding_omni_7b qwen2_audio_7b --max-audio-seconds "$MAX_AUDIO_SECONDS" --omni-max-audio-seconds "$OMNI_MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" "${FOLD_ARGS[@]}" "${SUBSET_ARGS[@]}" --seed "$SEED" --run-name "$OMNI_RUN" --require-env "$BASE_ENV"
  PACK_ARGS+=(--audio-run "$OMNI_RUN")
fi

if [[ "$PACK_AFTER" == "1" ]]; then
  python scripts/pack_embeddings.py "${PACK_ARGS[@]}" --out "benchmarks/results/${RUN_PREFIX}_${RUN_STAMP}_audio_embeddings.zip"
fi

echo "[all-audio] Done."
