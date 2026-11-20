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

## Manifold steering

`steer.py` tests whether the answer manifold is causal, following Wurgaft et al. (2026), "Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior". At a chosen executed block, the last prompt token's residual is moved along the answer manifold from one answer to another. The answer distribution is recorded along the way.

**Manifold fit.** One fit per site. Fit PCA (64 dimensions) on all prompts' last-token activations, take one centroid per answer, and fit a cubic spline through the centroids. The spline is periodic for weekdays and mod7, natural for age.

**Steering modes.** `off(h)` is the part of `h` outside the PCA subspace.

| Mode | New activation |
| --- | --- |
| `manifold_sub` | `off(h) + mu + V^T s(u(t))`, moving along the spline (shorter arc on rings) |
| `linear_sub` | `off(h) + mu + V^T ((1-t) z0 + t z1)`, the straight line in the same subspace |
| `linear_full` | `(1-t) c0 + t c1`, the paper's baseline, replacing the whole activation |

**Parts.** A site is the last shared block of a loop.

| Part | What it does |
| --- | --- |
| `single` | Steer one loop with that loop's own fit. Adds the `--match-blocks` grid if given. |
| `all_loops` | Steer every loop at the same `t`, each loop with its own fit. |
| `cross` | Fit at loop k, apply at loop k' (k ≠ k'). The diagonal comes from `single`. |

Standard models run `single` only, at every fourth layer.

**Defaults** follow the paper: 50 answer pairs (all 42 for 7-class tasks), 16 base prompts, 50 waypoints and 64 PCA dimensions.
- Ouro steers loops 1–4, and runs the cross grid over all four.
- Huginn steers loops 1, 2, 4, 8, 16, 24 and 32. Its cross grid uses loops 1, 8, 16, 24 and 32.

**Stages.**

```bash
python manifolds/steer.py capture --model ouro --task weekdays age   # activations + unsteered outputs
python manifolds/steer.py steer   --model ouro --task weekdays --shard 0/4
python manifolds/steer.py report  --model ouro --task weekdays age
python manifolds/steer.py run     --model ouro --task weekdays        # all three in one process
```

Each run writes to `manifolds/results_steer/<model>/<task>/`:

| File | Contents |
| --- | --- |
| `activations.npy` | float16 `[executions, prompts, hidden]`, the last prompt token after every executed block of every loop (Huginn's prelude included) |
| `natural_probs.npy` | Unsteered answer distribution (classes + other) per prompt |
| `meta.json` | Prompts, labels, execution names, answer tokens |
| `steer_*.npz` | Per shard: probabilities `[units, pairs, modes, waypoints, classes + other]` and the plan |
| `summary.json` | Metrics per configuration and mode |
| `steer_by_site.png`, `trajectories_*.png`, `cross_loop.png` | Plots |

The capture is reused when prompts, loops and dtype match. Pass `--recapture` to force a new one.

**Metrics.** All are computed on the output averaged over base prompts.

| Metric | Meaning |
| --- | --- |
| Energy | Bhattacharyya distance from the output to the behavior manifold, integrated over `t`. The behavior manifold is a spline through the square roots of the answer-centroid output distributions. Lower is more natural. |
| Visitation | Fraction of intermediate answers on the path that become the top answer at some `t` |
| Endpoint | Top answer at `t=0` and `t=1` matches the start and end answers |
| `p(other)` | Probability mass outside the answer tokens |
| Isometry (per site) | Pearson r between pairwise centroid distances in activations and in behavior, along the curve (geodesic) or straight-line |

**All GPUs (RunPod).** `steer_launch.py` captures each (model, task) and splits steering into shards. A queue hands the shards to free GPUs, then the reports are written on the CPU. Logs go to `results_steer/logs/`.

```bash
bash download_models.sh /workspace/models
python manifolds/steer_launch.py --models-root /workspace/models            # all models, all tasks
python manifolds/steer_launch.py --models ouro --tasks weekdays -- --waypoints 25
```
