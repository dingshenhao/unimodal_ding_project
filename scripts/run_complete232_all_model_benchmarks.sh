#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
FOLD_SPLIT_FILE="${FOLD_SPLIT_FILE:-configs/fold_split_5fold_seed42_complete_tasks_232.csv}"
TEXT_RUN_PREFIX="${TEXT_RUN_PREFIX:-complete232_all_text_models}"
AUDIO_RUN_PREFIX="${AUDIO_RUN_PREFIX:-complete232_all_audio_models}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-50}"
FOLDS="${FOLDS:-5}"
SEED="${SEED:-42}"

TEXT_BERT_RUN="${TEXT_RUN_PREFIX}_bert_sanitized_${RUN_STAMP}"
TEXT_OTHER_RUN="${TEXT_RUN_PREFIX}_other_models_${RUN_STAMP}"
AUDIO_BASELINE_RUN="${AUDIO_RUN_PREFIX}_wav2vec2_${RUN_STAMP}"
AUDIO_WAVLM_RUN="${AUDIO_RUN_PREFIX}_wavlm_${RUN_STAMP}"
AUDIO_XEUS_RUN="${AUDIO_RUN_PREFIX}_xeus_${RUN_STAMP}"
AUDIO_OMNI_RUN="${AUDIO_RUN_PREFIX}_experimental_omni_${RUN_STAMP}"
OUT_PACKAGE="benchmarks/results/complete232_all_model_benchmark_${RUN_STAMP}.zip"

python scripts/create_complete_task_fold_split.py --out "$FOLD_SPLIT_FILE"

RUN_PREFIX="$TEXT_RUN_PREFIX" RUN_STAMP="$RUN_STAMP" FOLD_SPLIT_FILE="$FOLD_SPLIT_FILE" COMPLETE_TASK_SUBSET=1 PACK_AFTER=0 EPOCHS="$EPOCHS" PATIENCE="$PATIENCE" FOLDS="$FOLDS" SEED="$SEED" bash scripts/run_all_text_models.sh

RUN_PREFIX="$AUDIO_RUN_PREFIX" RUN_STAMP="$RUN_STAMP" FOLD_SPLIT_FILE="$FOLD_SPLIT_FILE" COMPLETE_TASK_SUBSET=1 INCLUDE_EXPERIMENTAL=1 PACK_AFTER=0 EPOCHS="$EPOCHS" PATIENCE="$PATIENCE" FOLDS="$FOLDS" SEED="$SEED" bash scripts/run_all_audio_models.sh

python scripts/pack_embeddings.py \
  --include-failed \
  --text-run "$TEXT_BERT_RUN" \
  --text-run "$TEXT_OTHER_RUN" \
  --audio-run "$AUDIO_BASELINE_RUN" \
  --audio-run "$AUDIO_WAVLM_RUN" \
  --audio-run "$AUDIO_XEUS_RUN" \
  --audio-run "$AUDIO_OMNI_RUN" \
  --out "$OUT_PACKAGE"

echo "[complete232-all-model] text runs:"
echo "  benchmarks/results/text_finetune/${TEXT_BERT_RUN}"
echo "  benchmarks/results/text_finetune/${TEXT_OTHER_RUN}"
echo "[complete232-all-model] audio runs:"
echo "  benchmarks/results/audio_finetune/${AUDIO_BASELINE_RUN}"
echo "  benchmarks/results/audio_finetune/${AUDIO_WAVLM_RUN}"
echo "  benchmarks/results/audio_finetune/${AUDIO_XEUS_RUN}"
echo "  benchmarks/results/audio_finetune/${AUDIO_OMNI_RUN}"
echo "[complete232-all-model] package: ${OUT_PACKAGE}"
