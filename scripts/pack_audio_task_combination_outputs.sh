#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_STAMP="${RUN_STAMP:-}"
if [[ -z "$RUN_STAMP" ]]; then
  echo "Usage: RUN_STAMP=YYYYMMDD_HHMMSS bash scripts/pack_audio_task_combination_outputs.sh" >&2
  echo "Example: RUN_STAMP=20260531_003118 bash scripts/pack_audio_task_combination_outputs.sh" >&2
  exit 2
fi

RESULTS_DIR="${RESULTS_DIR:-benchmarks/results}"
TASK_DIR="${TASK_DIR:-benchmarks/results/audio_task_combinations}"
OUT="${OUT:-${RESULTS_DIR}/audio_task_combinations_all_${RUN_STAMP}.zip}"
WORK_DIR="$(mktemp -d)"
PKG_ROOT="${WORK_DIR}/audio_task_combinations_all_${RUN_STAMP}"

cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

mkdir -p "${PKG_ROOT}/packages" "${PKG_ROOT}/summaries" "${PKG_ROOT}/logs"

shopt -s nullglob
package_zips=("${RESULTS_DIR}"/audio_task_combinations_*_"${RUN_STAMP}"_fusion_task_embeddings.zip)
run_dirs=("${TASK_DIR}"/audio_task_combinations_*_"${RUN_STAMP}")
shopt -u nullglob

if [[ "${#package_zips[@]}" -eq 0 && "${#run_dirs[@]}" -eq 0 ]]; then
  echo "No audio task-combination outputs found for RUN_STAMP=${RUN_STAMP}" >&2
  exit 1
fi

for zip_path in "${package_zips[@]}"; do
  cp "$zip_path" "${PKG_ROOT}/packages/"
done

for run_dir in "${run_dirs[@]}"; do
  run_name="$(basename "$run_dir")"
  mkdir -p "${PKG_ROOT}/summaries/${run_name}" "${PKG_ROOT}/logs/${run_name}"
  for file in \
    run_config.json \
    README.md \
    fold_split_used.csv \
    task_embedding_manifest.csv \
    task_combination_results.csv \
    task_availability_all_loaded_entries.csv \
    task_availability_used_entries.csv; do
    if [[ -f "${run_dir}/${file}" ]]; then
      cp "${run_dir}/${file}" "${PKG_ROOT}/summaries/${run_name}/${file}"
    fi
  done
  if [[ -f "${run_dir}/run.log" ]]; then
    cp "${run_dir}/run.log" "${PKG_ROOT}/logs/${run_name}/run.log"
  fi
done

cat > "${PKG_ROOT}/README.md" <<EOF
# Audio Task Combination Outputs

RUN_STAMP: ${RUN_STAMP}

This package bundles the task-level audio embedding outputs and summary files.

## Directly usable embedding packages

See \`packages/\`:
- audio_task_combinations_wav2vec2_*_fusion_task_embeddings.zip
- audio_task_combinations_wavlm_*_fusion_task_embeddings.zip
- audio_task_combinations_xeus_*_fusion_task_embeddings.zip
- audio_task_combinations_experimental_omni_*_fusion_task_embeddings.zip, if experimental models were run

Each inner package contains task-level raw encoder embeddings:
- A_countdown
- B_sentence_repetition
- C_picture_description
- D_semantic_fluency

## Summary files

See \`summaries/<run_name>/\`:
- task_combination_results.csv
- task_embedding_manifest.csv
- fold_split_used.csv
- task_availability_used_entries.csv
- task_availability_all_loaded_entries.csv

Use \`fold_split_used.csv\` for the shared 5-fold split. For fold k, rows with \`fold == k\` are validation and all other rows are training.
EOF

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
python - "$PKG_ROOT" "$OUT" <<'PY'
import os
import sys
import zipfile
from pathlib import Path

src = Path(sys.argv[1])
out = Path(sys.argv[2])
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for path in src.rglob("*"):
        if path.is_file():
            z.write(path, path.relative_to(src.parent).as_posix())
print(out)
PY

echo "[pack-audio-task] wrote ${OUT}"
echo "[pack-audio-task] contents:"
python - "$OUT" <<'PY'
import sys
import zipfile
from pathlib import Path
path = Path(sys.argv[1])
with zipfile.ZipFile(path) as z:
    names = z.namelist()
print(f"files={len(names)} size={path.stat().st_size}")
for name in names[:80]:
    print(name)
if len(names) > 80:
    print(f"... {len(names) - 80} more")
PY
