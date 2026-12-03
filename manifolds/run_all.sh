#!/usr/bin/env bash
set -euo pipefail

# Run after installing requirements and downloading all five checkpoints.
# Usage: bash manifolds/run_all.sh [models_directory] [output_directory]
# Relative paths are resolved from the calling shell. Activate your Python env first.
if (( $# > 2 )); then
    echo "Usage: bash manifolds/run_all.sh [models_directory] [output_directory]" >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
models_dir="${1:-$repo_dir/models}"
output_dir="${2:-$repo_dir/manifolds/results_all}"
if ! python_bin="$(command -v "${PYTHON_BIN:-python}")"; then
    echo "Python was not found. Activate your environment or set PYTHON_BIN." >&2
    exit 1
fi
case "$python_bin" in
    /* | [A-Za-z]:/*) ;;
    *) python_bin="$PWD/$python_bin" ;;
esac

models_dir="$(cd -- "$models_dir" && pwd)"
checkpoints=(ouro-2.6b huginn qwen3-4b-base llama-3.2-3b inkling-2-mini)
for checkpoint in "${checkpoints[@]}"; do
    if [[ ! -f "$models_dir/$checkpoint/config.json" ]]; then
        echo "Missing checkpoint config: $models_dir/$checkpoint/config.json" >&2
        echo "Run download_models.sh with this models directory first." >&2
        exit 1
    fi
done

if ! inkling_python="$(command -v "${INKLING_PYTHON:-$python_bin}")"; then
    echo "Inkling Python was not found. Set INKLING_PYTHON to the Inkling environment's Python executable." >&2
    exit 1
fi
case "$inkling_python" in
    /* | [A-Za-z]:/*) ;;
    *) inkling_python="$PWD/$inkling_python" ;;
esac
"$inkling_python" -c '
import sys
if sys.version_info < (3, 11):
    raise SystemExit(
        "Inkling requires Python 3.11+; create a new environment with python3.11. "
        f"Selected interpreter is Python {sys.version.split()[0]}."
    )
'
if ! "$inkling_python" -c 'from transformers import Inkling2LoopForConditionalGeneration; import accelerate, matplotlib, numpy, plotly, scipy, sklearn, torch; from tqdm.auto import tqdm'; then
    echo "Inkling dependencies are missing. Install manifolds/requirements-inkling.txt in the INKLING_PYTHON environment." >&2
    exit 1
fi

# Fail before starting GPU work if dependencies or the destination are invalid.
"$python_bin" -c 'import matplotlib, numpy, plotly, scipy, sklearn, torch, transformers; from tqdm.auto import tqdm'
output_dir="$("$python_bin" -c '
from pathlib import Path
import sys
output, allowed = (Path(value).resolve() for value in sys.argv[1:])
if not output.is_relative_to(allowed) or output == allowed:
    raise SystemExit("Output directory must be a subfolder of manifolds/.")
print(output)
' "$output_dir" "$repo_dir/manifolds")"
cd -- "$repo_dir"

tasks=(weekdays mod7 age)
# A common grid through 28 blocks accommodates the shorter Llama baseline.
# Native Qwen evolution still includes all 36 layers.
# Weekdays: 0, 1, or 2 days before/after. Mod7: exactly one operation.
common_args=(--manifold "${tasks[@]}" --weekday-max-offset 2 --hops 1 \
    --with-answer --match-blocks 28)
llama_output="$output_dir/llama-3.2-3b"

echo "[1/3] Running all tasks sequentially on Ouro, Huginn, Qwen, Llama, and Inkling..."
"$python_bin" manifolds/manifold.py --model ouro \
    --model-dir "$models_dir/ouro-2.6b" --loops 4 \
    "${common_args[@]}" --within-loop-evolution --output "$output_dir"
"$python_bin" manifolds/manifold.py --model huginn \
    --model-dir "$models_dir/huginn" --loops 32 \
    "${common_args[@]}" --within-loop-evolution --output "$output_dir"
"$python_bin" manifolds/manifold.py --model standard \
    --model-dir "$models_dir/qwen3-4b-base" \
    "${common_args[@]}" --output "$output_dir"
"$python_bin" manifolds/manifold.py --model standard \
    --model-dir "$models_dir/llama-3.2-3b" \
    "${common_args[@]}" --output "$llama_output"

# Inkling uses a separate modern environment to preserve Ouro/Huginn dependencies.
"$inkling_python" manifolds/manifold.py --model inkling \
    --model-dir "$models_dir/inkling-2-mini" --loops 3 \
    "${common_args[@]}" --within-loop-evolution --output "$output_dir"

echo "[2/3] Comparing each dense baseline with Ouro, Huginn, and Inkling..."
for task in "${tasks[@]}"; do
    "$python_bin" manifolds/analysis.py compare \
        "$output_dir/standard/$task/evolution_$task.json" \
        "$output_dir/ouro/$task/evolution_$task.json" \
        "$output_dir/huginn/$task/evolution_$task.json" \
        "$output_dir/inkling/$task/evolution_$task.json" \
        --output "$output_dir/comparisons/$task/qwen3-4b-base"
    "$python_bin" manifolds/analysis.py compare \
        "$llama_output/standard/$task/evolution_$task.json" \
        "$output_dir/ouro/$task/evolution_$task.json" \
        "$output_dir/huginn/$task/evolution_$task.json" \
        "$output_dir/inkling/$task/evolution_$task.json" \
        --output "$output_dir/comparisons/$task/llama-3.2-3b"
done

echo "[3/3] Building individual PCA viewers and the whole-results dashboard..."
run_directories=("$output_dir/ouro" "$output_dir/huginn" \
    "$output_dir/standard" "$llama_output/standard" "$output_dir/inkling")
for run_directory in "${run_directories[@]}"; do
    for task in "${tasks[@]}"; do
        "$python_bin" manifolds/viewer.py "$run_directory/$task/pca_$task.json"
    done
done
"$python_bin" manifolds/plot_viewer.py "$output_dir"

echo "Finished. Open $output_dir/plot_viewer.html"
