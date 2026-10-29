# Weekday manifolds across model depth

This experiment asks whether representations of the starting weekday, day offset,
and answer weekday change through recurrent loops or ordinary transformer layers.
The model answers zero-shot. Its weights are never trained or updated. The
analysis estimates conditional means, PCA axes, and subspaces from one partition
of prompts, then compares held-out prompts in those same coordinates.

## Prepare the dataset once

Run commands from the repository root, with the existing experiment environment
activated:

```bash
python -m manifolds.tasks.weekday_data --output data/weekdays.jsonl
```

The default `extended` preset enumerates seven starting weekdays, offsets 0–13,
and three prompt templates: **294 examples**, with 42 examples per answer weekday.
Prompts end in `Answer:`. For example:

```text
Question: What day is 3 days after Monday?
Answer:
```

The answer `Thursday` is stored as a label, outside the prompt. Offsets 0 and 7
naturally have the starting weekday as their answer; this is part of the task.
There are no demonstrations, answer completions, or chain-of-thought instructions.

The `reference` preset recreates the **49-question prompt construction** from
[Wurgaft et al., Appendix A.1, Table 1](https://arxiv.org/html/2605.05115v1#A1):
seven starting weekdays crossed with offsets one through seven. Its literal
template is `Q: What day is {one..seven} days after {weekday}?\nA:`. The paper's
template uses `days` even for `one`.

```bash
python -m manifolds.tasks.weekday_data \
    --preset reference --output data/weekdays_reference.jsonl
```

Both datasets are procedural. No dataset download or new dependency is needed.
The extended preset is a balanced extension of the reference construction, rather
than a claim to reproduce all of the paper's analyses. The original reference
code is in [Goodfire's manifold-steering branch](https://github.com/goodfire-ai/causalab/tree/manifold_steering).
[Engels et al.](https://github.com/JoshEngels/MultiDimensionalFeatures/blob/main/intervention/days_of_week_task.py)
also enumerate weekday arithmetic problems procedurally, using a different prompt.

Generation writes JSONL and a `.metadata.json` sidecar with the settings, sources,
answer balance, and dataset SHA-256. Existing files are never overwritten. `--seed`
changes example order, without changing the enumerated conditions. Extended runs
can change the inclusive maximum offset with `--max-offset`; the reference preset
fixes offsets at 1–7.

Collection always reuses the prepared file. Run preparation again only when you
want different dataset settings, and give that dataset a different path.

## Run the experiment

The Bash wrapper collects activations and immediately analyzes the saved summary:

```bash
bash manifolds/run_weekdays.sh ouro
bash manifolds/run_weekdays.sh huginn
```

Defaults are `data/weekdays.jsonl`, a checkpoint in `models/<model>`, and a new
output directory `results/weekdays-<model>`. Supply the dataset and output as the
second and third positional arguments when comparing settings:

```bash
bash manifolds/run_weekdays.sh ouro \
    data/weekdays_reference.jsonl results/weekdays-ouro-reference
```

For a standard transformer, point `MODEL_DIR` at an existing local Hugging Face
causal-language-model checkpoint with its tokenizer:

```bash
MODEL_DIR=/path/to/local/checkpoint bash manifolds/run_weekdays.sh standard \
    data/weekdays.jsonl results/weekdays-standard
```

The shared loader recognizes ordered block containers at `model.layers` and
`transformer.h`. For a different compatible architecture, use the Python command
below with `--layers-path` to identify its ordered block container. Models must
expose block outputs with shape `[batch, tokens, hidden_size]` or tuples beginning
with that tensor. Loading uses local files only; the runner does not download a
checkpoint.

Useful environment settings:

| Setting | Default | Purpose |
| --- | --- | --- |
| `MODEL_DIR` | `models/<model>` | Local checkpoint directory. |
| `LOOPS` | Ouro 4; Huginn 32 | Number of recurrent passes. Standard models always use one forward. |
| `CAPTURE` | `blocks` | `blocks` captures each core block; `loops` captures the last core block per loop. Standard models capture every layer in either mode. |
| `DEVICE` | `cuda` | Device passed to PyTorch. |
| `DTYPE` | `bfloat16` | `bfloat16`, `float16`, or `float32`. |
| `PYTHON` | `python` | Python executable for both stages. |

For example, compare loop boundaries at a chosen recurrence count, or run on CPU:

```bash
LOOPS=8 CAPTURE=loops bash manifolds/run_weekdays.sh ouro \
    data/weekdays.jsonl results/weekdays-ouro-8-loops

DEVICE=cpu DTYPE=float32 bash manifolds/run_weekdays.sh ouro \
    data/weekdays.jsonl results/weekdays-ouro-cpu
```

Choose new output directories for new runs. The script refuses to replace an
existing run. Collection and analysis show `tqdm.auto` progress bars.

## Capture and storage

Every question contributes one activation per captured depth: the residual vector
at the **last prompt token**, before any answer tokens. Capture uses temporary
PyTorch forward hooks and the model's own forward implementation, with caching
disabled. Labels do not enter the model input.

Depth records include loop, block, module path, and total executed block count.
For Huginn, the executed-block count includes its prelude, but saved activations
cover only its recurrent core. Its terminal normalization and coda are excluded
from the capture. Ouro loop endpoints precede its outer normalization. The model
still executes its full requested forward to produce the final answer logits.
These capture locations are explicit architectural choices; they are not identical
normalization points across models.

Compact storage is the default. For each captured depth and condition, it retains
counts, activation sums, and sums of squared vector norms, separately for analysis
fit and held-out prompts. These recover conditional means and total within-class
Euclidean variance. It does not retain individual examples or full covariance
matrices, so arbitrary per-example probes and token trajectories cannot be
recovered from the summary.

To additionally save every sampled state, pass `--save-all-states` as the final,
fourth argument:

```bash
bash manifolds/run_weekdays.sh ouro \
    data/weekdays.jsonl results/weekdays-ouro-full --save-all-states
```

Each raw shard has shape `[captured_depth, 1, hidden_size]` in float32. Full-state
runs also save the compact summary. Weekday analysis currently fits no
per-example decoding probes, even when raw states are saved; those shards are
available for subsequent exploration.

## What the analysis measures

The adapter groups states by three variables: `answer_day`, `start_day`, and
`offset_mod7`. It reports, for each variable:

- Conditional means at each captured depth, drawn in shared three-dimensional
  PCA coordinates fitted only to analysis-fit means.
- Centroid spectra and participation ratio, plus between/within-class variance
  ratios for analysis-fit and held-out data.
- Pairwise mean principal angles between subspaces at different depths.
- Pairwise changes in normalized centroid distances, which remove translation,
  rotation, and uniform scale while preserving the labels' ordering.

Subspace rotation and geometry change are different measurements. A large
principal angle alone does not demonstrate that information was lost and rebuilt.
The plotted connecting segments use the known cyclic order; the plot does not
independently discover or prove a circle. **Seven centered weekday means have
rank at most six by construction.** Their participation ratio describes the
centroid spectrum, not the intrinsic dimension of the individual activations.

All template variants of one `(start_day, offset)` problem share a `group_id` and
stay in the same partition. For the complete default dataset, the deterministic
split holds out complete factorial diagonals. Both partitions preserve balanced
starting weekdays, offset residues, and answer weekdays. The reference dataset
also permits this split. In incomplete datasets the adapter falls back to grouping
and stratifying by answer; it requires at least two arithmetic groups per answer.
The requested test fraction is rounded to whole families or groups; actual group
membership and the split strategy are recorded in `run.json`.

The terms **analysis fit** and **held out** describe estimation of geometry, not
model training. Conditional means and PCA axes are estimated from analysis-fit
prompts; held-out means are projected with those saved axes. The model's weights
remain fixed throughout.

## Answer scoring

Behavior is measured at the **final requested model depth**, separately from the
captured intermediate representations. `candidate_accuracy` chooses the highest
log-likelihood continuation among the seven full weekday names. It scores a space
followed by the complete candidate, sums token log probabilities without length
normalization, and normalizes the seven scores to report candidate probabilities.
This is a closed-set measurement; it is not free-generation accuracy or the
unconditional probability of emitting any weekday.

Single-token candidates reuse the captured forward's final logits. Multi-token
names use additional teacher-forced forwards for each distinct continuation
prefix, after observation hooks are removed. Equal prefixes share a distribution.
For stochastic Huginn initialization, the initial forward uses `seed + example
index`; each continuation prefix uses that example seed plus the number of
generated prefix tokens. These are reproducible conditional scores under that
protocol, rather than a cached rollout with one initialization held fixed across
sequence lengths.

`greedy_next_token_accuracy` compares the unrestricted vocabulary argmax against
the correct weekday token only when **all seven candidates are single tokens**.
Otherwise it is null. It does not measure complete free-generated answers.
Final behavior is reported overall, by partition, and by offset. The code does
not apply an intermediate-depth logit lens or produce per-loop answer accuracy.

## Files and reuse

For an output directory such as `results/weekdays-ouro`:

```text
states/
  run.json                    # Configuration, split, capture layout, provenance
  index.jsonl                 # Labels, final behavior, optional shard paths
  condition_summary.npz        # Fit/held-out sufficient statistics
  example_000000.npy           # Only with --save-all-states
analysis/
  metrics.json
  answer_day_geometry.npz      # Also start_day and offset_mod7
  answer_day_manifold.png
  answer_day_depth_metrics.png
```

Reanalyze a complete collection without loading the model or regenerating data:

```bash
python -m manifolds.experiment analyze \
    --run results/weekdays-ouro/states \
    --output results/weekdays-ouro/analysis-rank2 --rank 2
```

The shared code is deliberately small:

| Module | Responsibility |
| --- | --- |
| `base.py` | `Task` protocol, common collection loop, candidate scoring, progress, run records. |
| `models.py` | Local model loading, upstream forward calls, temporary depth hooks. |
| `moments.py` | Streaming conditional statistics for discrete task variables. |
| `geometry.py` | Shared PCA, subspaces, spectra, probes, and normalized distances. |
| `analysis.py` | Generic conditional-summary analysis and plots. |
| `experiment.py` | Collection/analysis CLI and task selection. |
| `tasks/weekdays.py` | Weekday validation, grouping, capture position, labels, behavior. |
| `tasks/weekday_data.py` | Reusable dataset construction. |
| `tasks/word_wrap.py` | Existing word-wrap task using the same collection engine. |

The legacy word-wrap collection command remains available. Its existing analysis
uses the shared geometry helpers while retaining its count-specific outputs and
probe behavior. Existing saved word-wrap runs remain separate from weekday runs.

To add another controlled task:

1. Write a preparation command that creates reusable examples with stable example
   and group IDs. Keep correct answers and latent labels outside prompt text.
2. Add an adapter under `tasks/` implementing `base.Task`: `read_examples`,
   `configure`, `bind`, `prepare`, `measure`, and `index_fields`, plus `name`,
   `summary`, and `summary_filename` attributes.
3. Have `prepare` return `PreparedExample(input_ids, positions, rows)` with one
   label row per capture position. Choose an analysis-fit/held-out group split in
   `configure`; use `ConditionSummary` for discrete variables, or a task-specific
   accumulator when different sufficient statistics are required.
4. Register the task choice and adapter in `experiment.py`. The common collector
   handles execution and optional state saving. Use `analysis.py` for the existing
   conditional-summary format, or add a task-specific analysis dispatch when the
   task needs a different format.

For architectures requiring a different block container, the Python collection
CLI exposes it directly:

```bash
python -m manifolds.experiment collect --task weekdays --model standard \
    --model-dir /path/to/local/checkpoint --layers-path model.layers \
    --dataset data/weekdays.jsonl --output results/custom-weekdays/states
```
