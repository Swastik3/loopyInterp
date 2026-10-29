#!/usr/bin/env bash
# Small end-to-end run. For the research-scale protocol, see README.md.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-ouro}"
CORPUS="${2:-$PROJECT_ROOT/manifolds/data/smoke_corpus.txt}"
OUTPUT="${3:-$PROJECT_ROOT/results/wordwrap-$MODEL}"
PYTHON_BIN="${PYTHON:-python}"

case "$MODEL" in
    ouro) LOOPS="${LOOPS:-4}" ;;
    huginn) LOOPS="${LOOPS:-32}" ;;
    *) printf '%s\n' 'Usage: bash manifolds/run_word_wrap.sh [ouro|huginn] [corpus] [new-output-directory]' >&2; exit 2 ;;
esac

cd -- "$PROJECT_ROOT"
if [[ -e "$OUTPUT" ]]; then
    printf 'Choose a new output directory; it already exists: %s\n' "$OUTPUT" >&2
    exit 1
fi
if [[ ! -f "$PROJECT_ROOT/models/$MODEL/config.json" ]]; then
    printf '%s\n' 'Download the models first: bash download_models.sh' >&2
    exit 1
fi
mkdir -p -- "$OUTPUT"
"$PYTHON_BIN" -m manifolds.data --corpus "$CORPUS" --output "$OUTPUT/dataset.jsonl" \
    --widths 20,40,60 --max-characters 1000
"$PYTHON_BIN" -m manifolds.collect --model "$MODEL" --model-dir "$PROJECT_ROOT/models/$MODEL" \
    --dataset "$OUTPUT/dataset.jsonl" --output "$OUTPUT/states" --loops "$LOOPS" \
    --max-positions 64 --max-tokens 512
"$PYTHON_BIN" -m manifolds.analyze --run "$OUTPUT/states" --output "$OUTPUT/analysis"
