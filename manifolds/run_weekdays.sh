#!/usr/bin/env bash
# Reuse an existing weekday dataset; collection defaults to compact summaries.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-ouro}"
DATASET="${2:-$PROJECT_ROOT/data/weekdays.jsonl}"
OUTPUT="${3:-$PROJECT_ROOT/results/weekdays-$MODEL}"
PYTHON_BIN="${PYTHON:-python}"
STATE_ARGS=()
if [[ $# -gt 3 ]]; then
    if [[ $# -ne 4 || "$4" != "--save-all-states" ]]; then
        printf '%s\n' 'The optional fourth argument must be --save-all-states.' >&2
        exit 2
    fi
    STATE_ARGS=(--save-all-states)
fi
case "$MODEL" in
    ouro) LOOPS="${LOOPS:-4}" ;;
    huginn) LOOPS="${LOOPS:-32}" ;;
    standard) LOOPS=1 ;;
    *) printf '%s\n' 'Usage: bash manifolds/run_weekdays.sh [ouro|huginn|standard] [dataset.jsonl] [new-output-directory] [--save-all-states]' >&2; exit 2 ;;
esac
cd -- "$PROJECT_ROOT"
if [[ ! -f "$DATASET" ]]; then
    printf '%s\n' 'Prepare the dataset once: python -m manifolds.tasks.weekday_data --output data/weekdays.jsonl' >&2
    exit 1
fi
if [[ -e "$OUTPUT" ]]; then
    printf 'Choose a new output directory: %s\n' "$OUTPUT" >&2
    exit 1
fi
"$PYTHON_BIN" -m manifolds.experiment collect --task weekdays --model "$MODEL" \
    --model-dir "${MODEL_DIR:-$PROJECT_ROOT/models/$MODEL}" --dataset "$DATASET" \
    --output "$OUTPUT/states" --loops "$LOOPS" --capture "${CAPTURE:-blocks}" \
    --device "${DEVICE:-cuda}" --dtype "${DTYPE:-bfloat16}" "${STATE_ARGS[@]}"
"$PYTHON_BIN" -m manifolds.experiment analyze --run "$OUTPUT/states" --output "$OUTPUT/analysis"
