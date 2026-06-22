#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TEXT_ENV="${TEXT_ENV:-rec-text-torch26}"
BASE_ENV="${BASE_ENV:-rec-audio}"
WAVLM_ENV="${WAVLM_ENV:-rec-audio-wavlm}"
XEUS_ENV="${XEUS_ENV:-rec-xeus}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
FOLD_SPLIT_FILE="${FOLD_SPLIT_FILE:-configs/fold_split_5fold_seed42_complete_tasks_232.csv}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-50}"
FOLDS="${FOLDS:-5}"
SEED="${SEED:-42}"
TEXT_BATCH_SIZE="${TEXT_BATCH_SIZE:-1}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-20}"
OMNI_MAX_AUDIO_SECONDS="${OMNI_MAX_AUDIO_SECONDS:-8}"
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

TEXT_RUN="${TEXT_RUN:-complete232_text_models_${RUN_STAMP}}"
AUDIO_WAVLM_RUN="${AUDIO_WAVLM_RUN:-complete232_audio_wavlm_${RUN_STAMP}}"
AUDIO_XEUS_RUN="${AUDIO_XEUS_RUN:-complete232_audio_xeus_${RUN_STAMP}}"
AUDIO_OMNI_RUN="${AUDIO_OMNI_RUN:-complete232_audio_omni7_${RUN_STAMP}}"
TASK_WAVLM_RUN="${TASK_WAVLM_RUN:-complete232_task_wavlm_${RUN_STAMP}}"
TASK_XEUS_RUN="${TASK_XEUS_RUN:-complete232_task_xeus_${RUN_STAMP}}"
TASK_OMNI_RUN="${TASK_OMNI_RUN:-complete232_task_omni7_${RUN_STAMP}}"
TEXT_AUDIO_PACKAGE="benchmarks/results/complete232_text_audio_embeddings_${RUN_STAMP}.zip"
FUSION55_PACKAGE="benchmarks/results/fusion55_task_embeddings_${RUN_STAMP}.zip"
DELIVERY_PACKAGE="benchmarks/results/complete232_delivery_${RUN_STAMP}.zip"

run_logged() {
  local log_dir="$1"
  shift
  mkdir -p "$log_dir"
  echo "[complete232] $*"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" 2>&1 | tee "${log_dir}/run.log"
}

python scripts/create_complete_task_fold_split.py --out "$FOLD_SPLIT_FILE"

conda activate "$TEXT_ENV"
run_logged "benchmarks/results/text_finetune/${TEXT_RUN}" python benchmarks/finetune_text_semantic_models.py --device cuda --dtype float16 --text-batch-size "$TEXT_BATCH_SIZE" --models kalm_embedding_v2_5 bge_multilingual_gemma2 --complete-task-subset --fold-split-file "$FOLD_SPLIT_FILE" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" --seed "$SEED" --run-name "$TEXT_RUN"

conda activate "$WAVLM_ENV"
run_logged "benchmarks/results/audio_finetune/${AUDIO_WAVLM_RUN}" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models wavlm_large --complete-task-subset --fold-split-file "$FOLD_SPLIT_FILE" --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" --seed "$SEED" --run-name "$AUDIO_WAVLM_RUN" --require-env "$WAVLM_ENV"

conda activate "$XEUS_ENV"
run_logged "benchmarks/results/audio_finetune/${AUDIO_XEUS_RUN}" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --models xeus --include-xeus --enable-xeus --complete-task-subset --fold-split-file "$FOLD_SPLIT_FILE" --max-audio-seconds "$MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" --seed "$SEED" --run-name "$AUDIO_XEUS_RUN" --require-env "$XEUS_ENV"

conda activate "$BASE_ENV"
run_logged "benchmarks/results/audio_finetune/${AUDIO_OMNI_RUN}" python benchmarks/finetune_audio_semantic_models.py --device cuda --dtype float16 --include-omni --models lco_embedding_omni_7b --complete-task-subset --fold-split-file "$FOLD_SPLIT_FILE" --max-audio-seconds "$OMNI_MAX_AUDIO_SECONDS" --omni-max-audio-seconds "$OMNI_MAX_AUDIO_SECONDS" --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" --seed "$SEED" --run-name "$AUDIO_OMNI_RUN" --require-env "$BASE_ENV"

python scripts/pack_embeddings.py --include-failed --text-run "$TEXT_RUN" --audio-run "$AUDIO_WAVLM_RUN" --audio-run "$AUDIO_XEUS_RUN" --audio-run "$AUDIO_OMNI_RUN" --out "$TEXT_AUDIO_PACKAGE"

conda activate "$WAVLM_ENV"
run_logged "benchmarks/results/audio_task_combinations/${TASK_WAVLM_RUN}" python benchmarks/audio_task_combinations.py --device cuda --dtype float16 --models wavlm_large --combos fusion11 --require-complete-tasks --skip-tuned-head --fold-split-file "$FOLD_SPLIT_FILE" --max-audio-seconds "$MAX_AUDIO_SECONDS" --folds "$FOLDS" --seed "$SEED" --run-name "$TASK_WAVLM_RUN" --pack-out "benchmarks/results/${TASK_WAVLM_RUN}_fusion_task_embeddings.zip"

conda activate "$XEUS_ENV"
run_logged "benchmarks/results/audio_task_combinations/${TASK_XEUS_RUN}" python benchmarks/audio_task_combinations.py --device cuda --dtype float16 --models xeus --include-xeus --enable-xeus --combos fusion11 --require-complete-tasks --skip-tuned-head --fold-split-file "$FOLD_SPLIT_FILE" --max-audio-seconds "$MAX_AUDIO_SECONDS" --folds "$FOLDS" --seed "$SEED" --run-name "$TASK_XEUS_RUN" --pack-out "benchmarks/results/${TASK_XEUS_RUN}_fusion_task_embeddings.zip"

conda activate "$BASE_ENV"
run_logged "benchmarks/results/audio_task_combinations/${TASK_OMNI_RUN}" python benchmarks/audio_task_combinations.py --device cuda --dtype float16 --include-omni --models lco_embedding_omni_7b --combos fusion11 --require-complete-tasks --skip-tuned-head --fold-split-file "$FOLD_SPLIT_FILE" --max-audio-seconds "$OMNI_MAX_AUDIO_SECONDS" --omni-max-audio-seconds "$OMNI_MAX_AUDIO_SECONDS" --folds "$FOLDS" --seed "$SEED" --run-name "$TASK_OMNI_RUN" --pack-out "benchmarks/results/${TASK_OMNI_RUN}_fusion_task_embeddings.zip"

python scripts/pack_fusion55_task_embeddings.py --text-run "$TEXT_RUN" --audio-task-run "$TASK_WAVLM_RUN" --audio-task-run "$TASK_XEUS_RUN" --audio-task-run "$TASK_OMNI_RUN" --fold-split-file "$FOLD_SPLIT_FILE" --out "$FUSION55_PACKAGE"
python scripts/pack_complete232_delivery.py --text-audio-package "$TEXT_AUDIO_PACKAGE" --fusion55-package "$FUSION55_PACKAGE" --fold-split-file "$FOLD_SPLIT_FILE" --out "$DELIVERY_PACKAGE"

echo "[complete232] text/audio package: $TEXT_AUDIO_PACKAGE"
echo "[complete232] fusion55 package: $FUSION55_PACKAGE"
echo "[complete232] delivery package: $DELIVERY_PACKAGE"
