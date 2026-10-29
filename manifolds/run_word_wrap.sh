#!/usr/bin/env bash
# Collect and analyze an already prepared word-wrap dataset.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-ouro}"
DATASET="${2:-$PROJECT_ROOT/data/wordwrap_smoke.jsonl}"
OUTPUT="${3:-$PROJECT_ROOT/results/wordwrap-$MODEL}"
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
    *) printf '%s\n' 'Usage: bash manifolds/run_word_wrap.sh [ouro|huginn] [prepared-dataset.jsonl] [new-output-directory] [--save-all-states]' >&2; exit 2 ;;
esac

cd -- "$PROJECT_ROOT"
if [[ ! -f "$DATASET" ]]; then
    printf 'Prepared dataset not found: %s\nRun bash manifolds/prepare_word_wrap.sh first, or supply a prepared dataset path.\n' "$DATASET" >&2
    exit 1
fi
if [[ -e "$OUTPUT" ]]; then
    printf 'Choose a new output directory; it already exists: %s\n' "$OUTPUT" >&2
    exit 1
fi
if [[ ! -f "$PROJECT_ROOT/models/$MODEL/config.json" ]]; then
    printf '%s\n' 'Download the models first: bash download_models.sh' >&2
    exit 1
fi
mkdir -p -- "$OUTPUT"
"$PYTHON_BIN" -m manifolds.collect --model "$MODEL" --model-dir "$PROJECT_ROOT/models/$MODEL" \
    --dataset "$DATASET" --output "$OUTPUT/states" --loops "$LOOPS" \
    --max-positions 64 --max-tokens 512 "${STATE_ARGS[@]}"
"$PYTHON_BIN" -m manifolds.analyze --run "$OUTPUT/states" --output "$OUTPUT/analysis"
