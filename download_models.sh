#!/usr/bin/env bash
set -euo pipefail

# Usage: bash download_models.sh [destination_directory]
# Relative destinations are resolved from your current working directory.
if (( $# > 1 )); then
    echo "Usage: bash download_models.sh [destination_directory]" >&2
    exit 2
fi

models_dir="${1:-$(dirname -- "${BASH_SOURCE[0]}")/models}"

hf download ByteDance/Ouro-2.6B --local-dir "$models_dir/ouro-2.6b"
hf download tomg-group-umd/huginn-0125 --local-dir "$models_dir/huginn"
hf download Qwen/Qwen3-4B-Base --local-dir "$models_dir/qwen3-4b-base"
hf download meta-llama/Llama-3.2-3B --local-dir "$models_dir/llama-3.2-3b"

hf download thinkingmachines/Inkling-2-Mini --local-dir "$models_dir/inkling-2-mini"
