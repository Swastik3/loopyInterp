#!/usr/bin/env bash
# Wait for a model's dataset run to finish, then extract steering vectors and run Experiment 1
# Step 2A/2B on its cached activations (no model loading; any transformers version works).
# Usage: bash run_exp1.sh <huginn|ouro> <run_dir>
set -uo pipefail
cd "$(dirname "$0")"
model="$1"; run="$2"
until ls "$run"/DONE*_"$model" >/dev/null 2>&1; do sleep 60; done
python vectors.py --run_dir "$run" --model "$model" \
  && python exp1_step2.py --run_dir "$run" --model "$model" --steps 2a 2b \
  && touch "$run/EXP1_DONE_$model" || touch "$run/EXP1_FAILED_$model"
