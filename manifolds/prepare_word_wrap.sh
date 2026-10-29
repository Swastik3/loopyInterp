#!/usr/bin/env bash
# Prepare once; reuse this dataset across models and loop counts.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CORPUS="${1:-$PROJECT_ROOT/manifolds/data/smoke_corpus.txt}"
DATASET="${2:-$PROJECT_ROOT/data/wordwrap_smoke.jsonl}"
PYTHON_BIN="${PYTHON:-python}"

cd -- "$PROJECT_ROOT"
if [[ -e "$DATASET" ]]; then
    printf 'Dataset already exists; reuse it or choose a new path: %s\n' "$DATASET" >&2
    exit 1
fi
"$PYTHON_BIN" -m manifolds.data --corpus "$CORPUS" --output "$DATASET" \
    --widths "${WIDTHS:-20,40,60}" --max-characters "${MAX_CHARACTERS:-1000}"
