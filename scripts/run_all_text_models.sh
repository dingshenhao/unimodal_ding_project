#!/usr/bin/env bash
set -euo pipefail

# Run all text semantic fine-tuning jobs from the project root. BERT is run
# separately in float32 with runtime weight sanitization; the other text models
# run in float16 to keep larger encoders inside GPU memory.

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TEXT_ENV="${TEXT_ENV:-rec-text-torch26}"
RUN_PREFIX="${RUN_PREFIX:-text_finetune_all}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-50}"
FOLDS="${FOLDS:-5}"
SEED="${SEED:-42}"
TEXT_BATCH_SIZE="${TEXT_BATCH_SIZE:-1}"
FOLD_SPLIT_FILE="${FOLD_SPLIT_FILE:-}"
COMPLETE_TASK_SUBSET="${COMPLETE_TASK_SUBSET:-0}"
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
conda activate "$TEXT_ENV"

BERT_RUN="${BERT_RUN:-${RUN_PREFIX}_bert_sanitized_${RUN_STAMP}}"
OTHER_RUN="${OTHER_RUN:-${RUN_PREFIX}_other_models_${RUN_STAMP}}"
OTHER_TEXT_MODELS="${OTHER_TEXT_MODELS:-kalm_embedding_v2_5 qwen3_embedding_4b qwen3_embedding_8b qwen3_embedding_0_6b multilingual_e5_large_instruct bge_multilingual_gemma2 gte_qwen2_7b_instruct ritrieve_zh_v1}"
FOLD_ARGS=()
if [[ -n "$FOLD_SPLIT_FILE" ]]; then
  FOLD_ARGS=(--fold-split-file "$FOLD_SPLIT_FILE")
fi
SUBSET_ARGS=()
if [[ "$COMPLETE_TASK_SUBSET" == "1" ]]; then
  SUBSET_ARGS=(--complete-task-subset)
fi

run_text_job() {
  local run_name="$1"
  shift
  local log_dir="benchmarks/results/text_finetune/${run_name}"
  mkdir -p "$log_dir"
  echo "[all-text] run=${run_name}"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" 2>&1 | tee "${log_dir}/run.log"
}

run_text_job "$BERT_RUN" python benchmarks/finetune_text_semantic_models.py --device cuda --dtype float32 --models baseline_sentence_bert --include-known-bad --sanitize-nonfinite-weights --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" "${FOLD_ARGS[@]}" "${SUBSET_ARGS[@]}" --seed "$SEED" --run-name "$BERT_RUN"
run_text_job "$OTHER_RUN" python benchmarks/finetune_text_semantic_models.py --device cuda --dtype float16 --text-batch-size "$TEXT_BATCH_SIZE" --models $OTHER_TEXT_MODELS --epochs "$EPOCHS" --patience "$PATIENCE" --folds "$FOLDS" "${FOLD_ARGS[@]}" "${SUBSET_ARGS[@]}" --seed "$SEED" --run-name "$OTHER_RUN"

if [[ "$PACK_AFTER" == "1" ]]; then
  python scripts/pack_embeddings.py --include-failed --text-run "$BERT_RUN" --text-run "$OTHER_RUN" --out "benchmarks/results/${RUN_PREFIX}_${RUN_STAMP}_text_embeddings.zip"
fi

echo "[all-text] Done."
