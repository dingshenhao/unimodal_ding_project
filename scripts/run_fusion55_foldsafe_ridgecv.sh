#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
DELIVERY_ZIP="${DELIVERY_ZIP:-benchmarks/results/complete232_delivery_20260601_143014.zip}"
if [[ ! -f "$DELIVERY_ZIP" && -f "complete232_delivery_20260601_143014.zip" ]]; then
  DELIVERY_ZIP="complete232_delivery_20260601_143014.zip"
fi

OUT_DIR="${OUT_DIR:-benchmarks/results/fusion55_ridgecv_${RUN_STAMP}}"
PACK_OUT="${PACK_OUT:-benchmarks/results/fusion55_ridgecv_${RUN_STAMP}.zip}"
MODE="${MODE:-concat_fusion}"
ALPHAS="${ALPHAS:-0.1,1,10,100,1000,10000}"

python scripts/run_fusion55_foldsafe_ridgecv.py \
  --delivery-zip "$DELIVERY_ZIP" \
  --out-dir "$OUT_DIR" \
  --pack-out "$PACK_OUT" \
  --mode "$MODE" \
  --alphas "$ALPHAS"

echo "[fusion55-ridgecv] results dir: $OUT_DIR"
echo "[fusion55-ridgecv] package: $PACK_OUT"
