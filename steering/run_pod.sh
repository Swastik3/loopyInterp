#!/usr/bin/env bash
# Run on a RunPod pod. Code lives at /workspace/loopy/steering (network volume).
# Usage: bash run_pod.sh <huginn|ouro> <out_dir> [extra run_pipeline.py args]
#
# The two models need different transformers versions, so each pod runs one model:
#   huginn: 4.53.3 (its native version; its KV cache breaks on >=4.54)
#   ouro:   4.54.1 (needs >=4.54 imports; models.py shims its cache for the 4.54 Cache API)
#   inkling: 5.27.1 (native inkling2_loop); run with --max_new_tokens 1000 --batch_size 64 --max_batch_tokens 90000
set -euo pipefail
cd "$(dirname "$0")"
model="$1"; out="$2"; shift 2
case "$model" in
  huginn) tf="4.53.3" ;;
  ouro)   tf="4.54.1" ;;
  inkling) tf="5.27.1" ;;   # native Inkling 2 code; also needs numpy on this image
  *) echo "unknown model: $model" >&2; exit 1 ;;
esac
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8  # CPU ops crawl on all host cores
if [ -f /root/.judge_env ]; then set -a; source /root/.judge_env; set +a; fi   # OPENAI_API_KEY, off the volume
python -m pip install -q --break-system-packages --root-user-action=ignore \
  "transformers==$tf" "openai>=1.60" tqdm accelerate numpy 2>&1 | tail -2
mkdir -p "$out"
python run_pipeline.py --out_dir "$out" --model "$model" "$@"
