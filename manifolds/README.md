# Manifold experiments

`manifold.py` runs three synthetic tasks and keeps raw activations in RAM.

| Task | Dataset |
| --- | --- |
| `weekdays` | Seven starting weekdays, offsets 0–7, before/after, eight phrasings. 896 prompts. |
| `mod7` | Addition/subtraction modulo seven, with configurable operation counts. |
| `age` | Every starting age and answer age 0–9, four phrasings per pair. 400 prompts. |

`age` is the age-arithmetic task previously named `age2`. New outputs use `age/`, `pca_age.json`, and `evolution_age.json`. Saved age2 JSONs can still be opened in the viewer and used in analysis comparisons.

## Run

Use Python 3.10–3.12 and the CUDA build of Torch appropriate for your GPU. Run from the repository root with your environment activated.

```bash
python -m pip install -r manifolds/requirements.txt
models="/scratch0/$USER/models"
bash download_models.sh "$models"
tasks=(weekdays mod7 age)

python manifolds/manifold.py --model ouro \
  --model-dir "$models/ouro-2.6b" --loops 4 \
  --manifold "${tasks[@]}" --with-answer --match-blocks 36 \
  --output manifolds/results_answer

python manifolds/manifold.py --model huginn \
  --model-dir "$models/huginn" --loops 32 \
  --manifold "${tasks[@]}" --with-answer --match-blocks 36 \
  --output manifolds/results_answer

python manifolds/manifold.py --model standard \
  --model-dir "$models/qwen3-4b-base" \
  --manifold "${tasks[@]}" --with-answer --match-blocks 36 \
  --output manifolds/results_answer
```

Omitting `--manifold`, or selecting `all`, runs all three tasks. Defaults are Ouro at four loops, Huginn at 32, and standard models at one pass. Default checkpoint directories are `models/ouro-2.6b/`, `models/huginn/`, and `models/qwen3-4b-base/`. `--model-dir` supports custom locations and compatible older checkpoints.

`--capture loops` observes the last shared block per loop. `--capture blocks` observes every recurrent block using the loaded layer count. Standard capture observes each transformer layer, with `--layers-path` available for other layouts.

## Prompt formatting and scoring

Raw prompts are the default. `--chat-template` applies the tokenizer's system/user template and assistant generation header. `--with-answer` appends the gold answer and captures its last input token for geometry. To score predictions, omit `--with-answer` and use an output such as `--output manifolds/results_chat --chat-template`.

Weekdays and age use fixed datasets and ignore `--hops` and `--samples-per-hop`. Weekday offsets wrap modulo seven. Age uses signed offsets from −9 to 9 with answer ages 0–9. Both include zero offsets and aggregate readouts over prompts.

Mod7 shows exactly the requested number of additions/subtractions, with starts 0–6 and operands 1–6. `(5+5-2) mod 7 = ` expects `1`. Defaults are `--hops 1 2 4 8 --samples-per-hop 100 --seed 42`. Counts can be 0–9 and require at least seven samples each. Multiples of seven give balanced residues. Programs and starts are paired across counts. Readouts are grouped by count.

Final predictions are scored on all models when the answer is withheld. Digit scoring accepts equivalent bare and leading-space single-token variants, with tokenizer-specific separator handling recorded in metadata. Weekday scoring completes the first answer word and accepts whitespace/case variants. Its probability and rank diagnostics use accepted weekday-start tokens. Valid-answer choice selects among allowed answers by summed token probability.

Ouro readouts apply final normalization and the vocabulary head after each completed loop. Huginn uses its native full-sequence coda readout. Outputs include probability, reciprocal rank, and full-vocabulary `KL(loop || final)` curves. The final predicted token is determined separately for each prompt. Supplied-answer runs skip scoring and readouts.

## Outputs

Results are grouped under `manifolds/<output>/<model>/<task>/`. Each selected task folder is replaced after inference succeeds, immediately before saving. Use a new `--output` to retain a run. Raw activations stay in CPU RAM and are released after each task.

Each task saves combined/separate PCA views, feature-centroid views, a depth GIF, sampled joint metric MDS views, and PCA JSON. PCA fits individual prompts. `--pca-basis final` is the default, with `first` and `pooled` available. All depths share the fitting basis and mean. Feature colorings reuse coordinates, with variance annotations for the three PCs. Use `--plot-features` to select extra scalar colorings.

## Evolution and topology

`--evolution` analyzes completed loops or standard layers and saves evolution JSON plus geometry, alignment, curve/ring, curvature, and spline plots. Dimension estimates, CKA, drift, curvature, and tightness use original activations. Alignment uses a shared training-only PCA basis of up to 24 components. Holdout groups are weekday phrasings, mod7 programs, and age start–answer pairs.

Weekday/mod7 answer and start centroids use periodic splines and harmonic analysis. Age uses open natural cubic splines, linearity, and age-order correlation. Tightness measures held-out distance to the curve and assigned centroid divided by fitting-centroid RMS spread.

`evolution_topology_<task>.png` measures the longest Vietoris–Rips H1 lifetime on original-space answer centroids divided by centroid RMS spread. The dashed curve is the 95th percentile from 99 shuffles of answer assignments across prompts. Shuffles preserve weekday wording and offset, mod7 operation count, or age wording. The second panel shows harmonic fit or age linearity. The JSON saves small centroid distance matrices and persistence intervals at native and matched checkpoints.

`--match-blocks N` implies evolution and adds checkpoints every four executed blocks through N. N must be a multiple of four and at least eight. Huginn includes its prelude and stops counting at the recurrent core endpoint. The ordinary PCA capture points stay the same. Qwen3-4B-Base has 36 layers. Block count is a proxy for compute.

```bash
for task in weekdays mod7 age; do
  python manifolds/analysis.py compare \
    "manifolds/results_answer/standard/$task/evolution_$task.json" \
    "manifolds/results_answer/ouro/$task/evolution_$task.json" \
    "manifolds/results_answer/huginn/$task/evolution_$task.json"
done
```

Comparisons require matching ordered examples, labels, seed, block grid, prompt mode, and supplied-answer setting. They plot native geometry by relative depth, matched-block geometry, and four-block drift/alignment. If all runs contain topology, `centroid_topology.png` compares persistence on both grids. Outputs go under `manifolds/results/comparisons/<task>/` with condition subfolders.

## Viewer

```bash
python manifolds/viewer.py manifolds/results_answer/huginn/age/pca_age.json
```

The viewer manually exports self-contained HTML beside the JSON. Rotate, zoom, change depth or feature, and toggle centroids with its controls. NumPy and Plotly are required. The viewer also accepts earlier JSONs.

## GPU memory

Qwen3-4B-Base uses about 8 GB for BF16/FP16 weights, plus inference memory depending on input length. Use `--dtype float16` when BF16 is unavailable. For larger standard models across GPUs, install Accelerate and use `--device cuda --device-map auto`. Inference handles one prompt at a time without KV caching.

## Shared weekday / mod-7 manifold (`cross_manifold.py`)

Asks whether weekday arithmetic and mod-7 arithmetic use the same cyclic manifold.
`capture` (GPU) saves last-token residuals for weekdays, mod7 (105 per operation count,
so residues are balanced) and age at every 4th executed block of Ouro (48 of 192 at four
loops) or every Qwen layer. It does this at two positions: `prompt` (the token before the answer)
and `answer` (the appended gold answer token). `analyze` (CPU) works on the 7 answer
centroids of each task at every depth:

- **Subspace overlap**: mean cos² of principal angles between the top-k centroid PCA
  subspaces (k = 2 ring plane, 3, 6 = full span), against label-shuffled mod7 centroids
  and the age task.
- **Variance captured**: share of one task's centroid variance inside the other's basis.
- **Cyclic alignment**: in the weekday basis, the best map weekday k ↔ residue
  (r·k + s) mod 7 (r = −1 is a reflection) by mean cosine. Its p-value is exact: the
  best-of-14 score is compared against all 360 relabeling cosets. Also reported in the
  mod7 basis and in the full space, and split by operation count.
- **Shape similarity**: distance-matrix correlation under the best map, which ignores
  position and subspace.

```bash
bash manifolds/run_pod.sh            # RunPod: download, capture Ouro + Qwen, analyze
python manifolds/cross_manifold.py analyze --correct-only   # prompt position only
python manifolds/cross_manifold.py split-half               # noise ceiling for the overlap metrics
```

`split-half` gives the ceiling for "same manifold". It halves each task's prompts 50 times
(stratified by answer) and compares within-task agreement (weekday half vs weekday half,
mod7 vs mod7) against cross-task agreement at the same prompt count. The output is
`analysis*/split_half.json` and `results_cross/split_half{,_correct}.png`.

Outputs go to `manifolds/results_cross/<model>/<position>/analysis/`. This holds `summary.png`
(all metrics vs depth), `shared_blockNNN.png` (both rings in each task's PCA basis,
with matched pairs dashed), `cosine_blockNNN.png`, `shared_basis.html` (rotatable, with a
depth slider) and `summary.json`. `results_cross/comparison.png` overlays all conditions by
relative depth. Activations (`*_acts.npy`, about 1.5 GB in total) stay beside them for re-analysis.

**3D viewer (`cross_viewer.py`).** Like `viewer.py`, but both tasks share one 3D basis and
every condition is in one offline page. `extract` (needs the activations) fits three bases
per depth (weekday centroid PCs, mod7 centroid PCs, joint PCs of both scale-matched rings),
projects every prompt and saves a small `analysis/view_points.json`. `render` rebuilds
`results_cross/viewer.html` from those JSON files, with no activations needed. In the page
you can switch condition, basis and depth (with Play), and color by cycle position under the
best map, own label, task, hops or correctness. You can also toggle prompts, centroid rings,
matched pairs, ring-size equalizing and correct-only. Each task is centered on its own
centroid mean.

```bash
python manifolds/cross_viewer.py extract   # where the *_acts.npy are (run_pod.sh does this)
python manifolds/cross_viewer.py render    # anywhere, from view_points.json
```
