#!/usr/bin/env bash
# Weekday vs mod-7 shared-manifold experiment on a RunPod pod.
#
# Put the repo on the network volume (outputs must live inside manifolds/), e.g.
#   git clone -b manifold2 https://github.com/Swastik3/loopyInterp.git /workspace/manifold2
#   bash /workspace/manifold2/manifolds/run_pod.sh            # ouro + standard, then analyze
#   bash /workspace/manifold2/manifolds/run_pod.sh ouro       # one model, then analyze
#   bash /workspace/manifold2/manifolds/run_pod.sh analyze    # CPU-only re-analysis
#
# Extra args after the model name go to `cross_manifold.py capture`.
# Both models run on transformers 4.55.4 with use_cache=False (checked on tiny
# random Ouro/Qwen3 checkpoints), so one pod handles both. Any >=24 GB GPU is plenty.
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS="${MODELS:-/workspace/models}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}" TOKENIZERS_PARALLELISM=false

# Keep the image's CUDA torch; pin only what the code depends on.
python -m pip install -q --break-system-packages --root-user-action=ignore \
  "transformers==4.55.4" "huggingface-hub==0.34.4" "tokenizers==0.21.4" \
  "safetensors==0.6.2" numpy scikit-learn scipy matplotlib "plotly>=5.24,<7" "tqdm>=4.66,<5" 2>&1 | tail -2

target="${1:-all}"; shift || true

run_model() {
  local model="$1" repo dir; shift
  case "$model" in
    ouro)     repo=ByteDance/Ouro-2.6B; dir=ouro-2.6b ;;
    standard) repo=Qwen/Qwen3-4B-Base;  dir=qwen3-4b-base ;;
  esac
  if [ ! -f "$MODELS/$dir/config.json" ]; then
    hf download "$repo" --local-dir "$MODELS/$dir"
  fi
  HF_HUB_OFFLINE=1 python manifolds/cross_manifold.py capture \
    --model "$model" --model-dir "$MODELS/$dir" "$@"
}

case "$target" in
  all)            run_model ouro "$@"; run_model standard "$@" ;;
  ouro|standard)  run_model "$target" "$@" ;;
  analyze)        ;;
  *) echo "usage: run_pod.sh [all|ouro|standard|analyze] [capture args]" >&2; exit 2 ;;
esac

python manifolds/cross_manifold.py analyze
python manifolds/cross_manifold.py analyze --correct-only --only ouro/prompt standard/prompt
python manifolds/cross_viewer.py extract
echo "Results: $(pwd)/manifolds/results_cross  (activations *.npy are large; pull only analysis*/, comparison*.png and viewer.html)"
