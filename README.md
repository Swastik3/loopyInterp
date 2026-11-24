# Recurrence vs Interpretability: A Study on Looped Transformers

## Model Comparison

| | Huginn | Ouro | Nanbeige |
|---|---|---|---|
| **How it's trained** | Random number of loops each step (usually 20 to 40, sometimes way more); learns from only the last 8 loops to save memory | Always 4 loops (started at 8, but that was unstable); learns from every loop at once, plus an exit gate that learns when to stop | Always exactly 2 loops; trained from scratch, which beat looping an already-trained model |
| **Real layers** | 8 (2 start + 4 looped + 2 end) | 24 (1.4B) or 48 (2.6B), all looped | 22, all looped |
| **Layers of compute (default)** | 132 at 32 loops | 96 (1.4B) or 192 (2.6B) at 4 loops | 44 at 2 loops |
| **How loss is calculated** | Only on the final answer after the last loop | After every loop, blended by how likely the model is to stop there | Once, on the final output after both passes |
| **Default loops** | 32 | 4 | 2 |
| **Loops you can set** | 1 to 64+, generally better the longer you run | 1 to 8; past 4 slowly hurts, below 4 is faster but less accurate | Fixed at 2 |
## Directions (Steering and Probing)

### Experiment 1:

**Transport maps: derive the loop-j vector from the loop-i vector.** 

- Instead of extracting a separate vector per loop, learn a single linear map Tij that carries directions between loops, and test whether one map works for *all* concepts. If it does, the loop changes the coordinate system in a concept-independent way, which is a strong structural claim. Precedent: Jacobian-lens transports exist for reading content, not for constructing steering vectors

## Default checkpoints

```bash
bash download_models.sh                         # repository's models/ directory
bash download_models.sh /scratch/$USER/models   # optional destination directory
```

The script downloads `ByteDance/Ouro-2.6B` into `ouro-2.6b/`,
`tomg-group-umd/huginn-0125` into `huginn/`, `Qwen/Qwen3-4B-Base` into
`qwen3-4b-base/`, and `meta-llama/Llama-3.2-3B` into `llama-3.2-3b/`
below the destination. Existing Ouro-1.4B files are preserved.
Custom locations and older checkpoints remain accessible with `--model-dir`.

Llama downloads require access to the Meta model on Hugging Face and an
authenticated `hf auth login` session. This is the base checkpoint, not Instruct.

```bash
python manifolds/manifold.py --model ouro --manifold mod7
python manifolds/manifold.py --model standard --manifold weekdays
```

Llama-3.2-3B is an additional dense baseline with 28 layers and approximately
3.2B parameters (about 6.4 GB of BF16/FP16 weights, excluding inference memory).
Use the standard loader and a separate output parent to preserve Qwen results:

```bash
models="/scratch0/$USER/models"
hf download meta-llama/Llama-3.2-3B --local-dir "$models/llama-3.2-3b"
python manifolds/manifold.py --model standard \
  --model-dir "$models/llama-3.2-3b" \
  --manifold weekdays mod7 age --with-answer --match-blocks 28 \
  --output manifolds/results_llama_answer
```

For matched-block comparisons with Llama, run Ouro and Huginn with the same
`--match-blocks 28` grid and prompt settings. See `manifolds/README.md` for
comparison commands. Qwen remains the default standard checkpoint.

Ouro defaults to four loops (48 × 4 = 192 block applications); Huginn defaults
to 32 loops. Standard models run one pass. All models produce manifold PNGs, a
depth GIF, PCA JSON, and final-answer accuracy when the answer is withheld.
Ouro and Huginn also provide native loop-readout diagnostics. Qwen3-4B-Base is a memory-constrained baseline; parameters, depth, and FLOPs
are not matched to Ouro.


## Standard baseline on a 16 GB GPU

The default standard checkpoint is Qwen3-4B-Base. Its approximately
4B parameters need about 8 GB (7.5 GiB) for BF16/FP16 weights, leaving room for
the project's single-prompt, cache-free inference. This is a memory estimate,
not a measured GPU peak. Use the existing BF16 default on supported GPUs, or
`--dtype float16` when BF16 is unavailable. FP32 weights alone are about 16 GB.

The checkpoint lives in `models/qwen3-4b-base/`; old Qwen3-8B-Base weights in
`models/standard/` are preserved and never selected by the new default. Existing
`--model-dir` arguments must point to the new folder to use 4B. Result folders
remain `manifolds/results/standard/<task>/`. Standard models also score final answers.

```bash
hf download Qwen/Qwen3-4B-Base --local-dir models/qwen3-4b-base
python manifolds/manifold.py --model standard --manifold weekdays
```
