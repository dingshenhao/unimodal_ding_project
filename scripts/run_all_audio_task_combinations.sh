#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE_ENV="${BASE_ENV:-rec-audio}"
WAVLM_ENV="${WAVLM_ENV:-rec-audio-wavlm}"
XEUS_ENV="${XEUS_ENV:-rec-xeus}"
RUN_PREFIX="${RUN_PREFIX:-audio_task_combinations}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
COMBOS="${COMBOS:-all}"
FOLD_SPLIT_FILE="${FOLD_SPLIT_FILE:-configs/fold_split_5fold_seed42.csv}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-20}"
OMNI_MAX_AUDIO_SECONDS="${OMNI_MAX_AUDIO_SECONDS:-8}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-50}"
FOLDS="${FOLDS:-5}"
SEED="${SEED:-42}"
INCLUDE_EXPERIMENTAL="${INCLUDE_EXPERIMENTAL:-0}"
SKIP_TUNED_HEAD="${SKIP_TUNED_HEAD:-0}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-1}"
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

COMMON_ARGS=(
  --device cuda
  --dtype float16
  --combos "$COMBOS"
  --fold-split-file "$FOLD_SPLIT_FILE"
  --folds "$FOLDS"
  --seed "$SEED"
  --epochs "$EPOCHS"
  --patience "$PATIENCE"
  --max-audio-seconds "$MAX_AUDIO_SECONDS"
  --omni-max-audio-seconds "$OMNI_MAX_AUDIO_SECONDS"
)

if [[ "$SKIP_TUNED_HEAD" == "1" ]]; then
  COMMON_ARGS+=(--skip-tuned-head)
fi

run_task_job() {
  local env_name="$1"
  local run_name="$2"
  shift 2
  local log_dir="benchmarks/results/audio_task_combinations/${run_name}"
  mkdir -p "$log_dir"
  echo "[audio-task] env=${env_name} run=${run_name}"
  conda activate "$env_name"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" 2>&1 | tee "${log_dir}/run.log"
}

FAILED_JOBS=()

run_or_record() {
  local run_name="$1"
  shift
  if ! "$@"; then
    echo "[audio-task] WARNING: ${run_name} failed; continuing with remaining jobs." >&2
    FAILED_JOBS+=("$run_name")
  fi
}

BASELINE_RUN="${BASELINE_RUN:-${RUN_PREFIX}_wav2vec2_${RUN_STAMP}}"
WAVLM_RUN="${WAVLM_RUN:-${RUN_PREFIX}_wavlm_${RUN_STAMP}}"
XEUS_RUN="${XEUS_RUN:-${RUN_PREFIX}_xeus_${RUN_STAMP}}"
OMNI_RUN="${OMNI_RUN:-${RUN_PREFIX}_experimental_omni_${RUN_STAMP}}"

run_or_record "$BASELINE_RUN" run_task_job "$BASE_ENV" "$BASELINE_RUN" python benchmarks/audio_task_combinations.py "${COMMON_ARGS[@]}" --models baseline_wav2vec2_base_960h --run-name "$BASELINE_RUN" --pack-out "benchmarks/results/${BASELINE_RUN}_fusion_task_embeddings.zip"
run_or_record "$WAVLM_RUN" run_task_job "$WAVLM_ENV" "$WAVLM_RUN" python benchmarks/audio_task_combinations.py "${COMMON_ARGS[@]}" --models wavlm_large --run-name "$WAVLM_RUN" --pack-out "benchmarks/results/${WAVLM_RUN}_fusion_task_embeddings.zip"
run_or_record "$XEUS_RUN" run_task_job "$XEUS_ENV" "$XEUS_RUN" python benchmarks/audio_task_combinations.py "${COMMON_ARGS[@]}" --models xeus --include-xeus --enable-xeus --run-name "$XEUS_RUN" --pack-out "benchmarks/results/${XEUS_RUN}_fusion_task_embeddings.zip"

if [[ "$INCLUDE_EXPERIMENTAL" == "1" ]]; then
  run_or_record "$OMNI_RUN" run_task_job "$BASE_ENV" "$OMNI_RUN" python benchmarks/audio_task_combinations.py "${COMMON_ARGS[@]}" --include-omni --models lco_embedding_omni_3b lco_embedding_omni_7b qwen2_audio_7b --run-name "$OMNI_RUN" --pack-out "benchmarks/results/${OMNI_RUN}_fusion_task_embeddings.zip"
fi

echo "[audio-task] Done. Zips:"
ls -lh benchmarks/results/*"${RUN_STAMP}"*_fusion_task_embeddings.zip || true

if [[ "${#FAILED_JOBS[@]}" -gt 0 ]]; then
  echo "[audio-task] Failed jobs: ${FAILED_JOBS[*]}" >&2
  if [[ "$ALLOW_PARTIAL" != "1" ]]; then
    exit 1
  fi
fi
