#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python -m pip install huggingface-hub pyarrow

hf download Salesforce/wikitext \
    wikitext-2-raw-v1/train-00000-of-00001.parquet \
    --repo-type dataset \
    --local-dir data/wikitext

python -m manifolds.prepare_wikitext \
    --input data/wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet \
    --output data/wikitext_prose.jsonl
