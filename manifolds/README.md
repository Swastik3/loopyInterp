# Manifold plots

`manifold.py` contains dataset builders based on
[Goodfire's data.py](https://github.com/goodfire-ai/sae-manifold/blob/main/data.py),
plus calendar-date and multi-hop reasoning experiments, model loading, recurrent hooks, and PCA
plotting. The reference-derived builders preserve its prompts, labels,
filtering, and sampling rules.

`viewer.py` contains the interactive HTML exporter and its standalone JSON CLI.
It needs NumPy and Plotly, without Torch, Transformers, or model checkpoints.

From the repository root, in an activated Python 3.10–3.12 environment:

```bash
python -m pip install -r manifolds/requirements.txt
bash download_models.sh
python manifolds/manifold.py --model ouro --manifold all
python manifolds/manifold.py --model huginn --manifold days
```

The defaults are Ouro-2.6B (`models/ouro-2.6b/`), Huginn
(`models/huginn/`), and Qwen3-4B-Base (`models/qwen3-4b-base/`). Existing Ouro-1.4B
files in `models/ouro/` are preserved. To use those older weights explicitly,
pass `--model ouro --model-dir models/ouro`.

Choose another download destination with an optional directory argument:

```bash
bash download_models.sh /scratch/$USER/models
python manifolds/manifold.py --model ouro --model-dir /scratch/$USER/models/ouro-2.6b --manifold grid
python manifolds/manifold.py --model standard --model-dir /scratch/$USER/models/qwen3-4b-base --manifold days
```

Relative download destinations use the calling shell's current directory;
quote paths containing spaces. With no argument, downloads go under the
repository's `models/` regardless of the calling directory.

Standard models save manifold PNGs, the depth GIF, and PCA JSON. For `weekdays`,
`age2`, and `mod7`, they also score the final prediction using the native
output head and save `accuracy_<task>.png` and the `evaluation` JSON section.
Intermediate readout diagnostics apply to Ouro and Huginn.

Ouro-2.6B has 48 shared blocks: at the default four loops, `--capture loops`
records four states per prompt and `--capture blocks` records 192. Layer counts
are discovered from the loaded model; older Ouro checkpoints remain supported.
Qwen3-4B-Base is a memory-constrained baseline; parameters, depth, and FLOPs are not matched to Ouro.
Run metadata records the checkpoint directory, model type, layer count, and
hidden size. Result folders remain grouped as `ouro/`, `huginn/`, and `standard/`;
use a fresh `--output` when comparing Ouro versions to preserve earlier results.

Omitting `--manifold` runs all registered experiments. Select several to load the
model once:

```bash
python manifolds/manifold.py --model huginn --manifold days age temperature
```

## Reference datasets

| Name | Source and selection | Available labels (default first) |
| --- | --- | --- |
| `colors` | `burkelibbey/colors`; every tenth row; HLS lightness and saturation each within [0.2, 0.8] | `hue`, `lightness`, `saturation`, `hex` |
| `age` | Ages 1–99; exact reference wording, including the trailing space | `age` |
| `temperature` | Fahrenheit −30 through 119 | `fahrenheit`, `celsius` |
| `geography` | `jamescalam/world-cities-geo`; every third row | `continent`, `latitude`, `longitude`, `country`, `region` |
| `days` | 7 weekdays × 8 times of day; 56 prompts | `day_idx`, `day`, `time_idx`, `time` |
| `date` | All 365 dates, January 1 through December 31, excluding February 29 | `day_of_year`, `month`, `month_name`, `day` |
| `years` | Years 1800–1998; 199 prompts, matching the reference's actual exclusive endpoint | `year`, `decade_digit`, `decade` |
| `formality` | `osyvokon/pavlick-formality-scores`, training split; first 1000 valid sentences | `formality` |

Geography prompts contain coordinates and end with “are in the country of”,
exactly as in the reference. The descriptive tasks measure geometry. The
reasoning tasks below also measure final-answer accuracy for Ouro and Huginn. Neither assumes
that a manifold exists.

## Multi-hop reasoning

Five tasks require a single digit as the target next token:

- `pointer_chase`: a shuffled table defines `next(0)` through `next(19)`.
  Starting from a state, follow `next` the requested number of times.
- `relation_chain`: shuffled tables define `red` and `blue`. Starting from a
  state, apply the requested prefix of a displayed operation sequence.
- `cyclic`: rotate forward, rotate backward, and reflect on a fixed ring of
  seven positions. Return the final position, 0–6.
- `cyclic2`: the same ring with forward and backward rotations only, without reflection.
- `mod7`: evaluate an addition/subtraction expression modulo seven; one operator per hop.

For example, if `next(2) = 5` and `next(5) = 8`, starting at 2 and taking two
hops gives target `8`. A final state of 18 also gives target `8`: the response
is always the last digit of the final state. The prompt includes the entire lookup table,
ends in `Answer:`, and does not append a solved answer or worked-out path.
The completion is the digit directly after the colon, with no leading space.

```bash
# Quick pilot: 20 examples per hop count, 80 examples per task.
python manifolds/manifold.py --model huginn --manifold pointer_chase relation_chain --hops 1 2 4 8 --samples-per-hop 20

# Compare loop budgets on identical generated examples.
python manifolds/manifold.py --model huginn --manifold pointer_chase --hops 0 1 2 4 8 --loops 8 --output manifolds/results_r8
python manifolds/manifold.py --model huginn --manifold pointer_chase --hops 0 1 2 4 8 --loops 32 --output manifolds/results_r32
```

Defaults are hops `1 2 4 8`, 100 examples per hop, and seed 42. Hop counts may
range from 0 through 9; zero is a direct-answer control. For `pointer_chase`
and `relation_chain`, `--samples-per-hop` must be a positive multiple of 20.
Every lookup graph uses all 20 starting states,
so each hop condition has exactly balanced target digits. Each relation is a
random 20-cycle, avoiding the short wrap-around of a ten-state cycle at eight hops.
Random permutation tables prevent answer-frequency shortcuts; their rows are shuffled. Graphs,
starting digits, fact order, and the full operation list are shared across hop
conditions within a run. For a fixed task, the prompt text differs across hop
conditions only in the requested count. Keep the hop list, sample count, and
seed identical when comparing models or loop budgets. Increasing the sample
count adds new graphs, rather than repeatedly sampling the same 20 questions.
The model random seed is `seed + instance` for these tasks, pairing Huginn's
random initial state across hop conditions for the same graph and starting digit.

Before inference, the tokenizer must encode each target as exactly one added
token at its actual prompt boundary. Inference uses one forward pass per
example, without generated chain-of-thought, answer tokens in the input, or
teacher forcing. Evaluation reads the model's actual final output logits;
captured recurrent states are not treated as output logits or decoded by probes.

For Ouro and Huginn, each reasoning task also saves `accuracy_<task>.png`. It distinguishes strict
**unrestricted next-token accuracy** from **digit-only choice accuracy**, which
selects the digit with the highest total probability among the valid digits (0–9 for lookup
tasks, 0–6 for `cyclic`, `cyclic2`, and `mod7`). The latter isolates reasoning from
answer-format mistakes; it is not unrestricted generation accuracy. Uniform
random valid-answer choice scores 10% for lookup tasks and 1/7 (about 14.3%)
for the cyclic and modular tasks. Scores, probabilities, answer-token IDs, and
per-example predictions are saved in the existing PCA JSON under `evaluation`.
They align with the prompt order. No additional activation files are written.

Default coloring is `answer`. Other scalar labels include `final_state`, `start`, `hops`,
`graph_id`, and `instance`. Each JSON label dictionary also retains the true
intermediate `path` and applied `operations` for future analysis; these labels
never go into the prompt as solutions. The tasks have ten discrete answer
states; connecting digit means in a plot does not establish a continuous manifold.

An advantage for Ouro or Huginn must be measured, not assumed. First check
whether accuracy improves with more loops as hop count increases, using the
same examples. Standard-transformer runs use `--model standard --model-dir ...`.
Comparisons across pretrained models also reflect differences in size and
training, not just recurrence. Accuracy is currently measured only at the
final output of each run. Native per-loop probability diagnostics are described below.

### Cyclic reasoning

The ring order is always `0 → 1 → 2 → 3 → 4 → 5 → 6 → 0`, across all examples:

- Rotate forward `k`: `(x + k) % 7`.
- Rotate backward `k`: `(x - k) % 7`.
- Reflect: `(-x) % 7`, swapping 1↔6, 2↔5, and 3↔4 while keeping 0 fixed.

Rotation sizes are 1–6. Every generated program of at least three operations
starts with a shuffled mixture containing a forward rotation, a backward
rotation, and a reflection. Order matters because rotations and reflections
do not generally commute. The model can still discover algebraic shortcuts;
the task does not enforce one reasoning operation per recurrent loop.

For example, start at 2, rotate forward 3, reflect, then rotate backward 2:
`2 → 5 → 2 → 0`. The single-token target is `0`. Prompts describe the rules
and list exactly the `hops` operations to execute, with no unused suffix.
Zero-hop prompts explicitly say to stay at the starting position. Prompt length
therefore grows with hop count, which can also influence activation geometry. Intermediate solutions are stored only as JSON labels.

```bash
python manifolds/manifold.py --model huginn --manifold cyclic --hops 0 1 2 4 8 --samples-per-hop 28
```

Use a multiple of seven examples per hop for exact answer balance. At least
seven are required. The default 100 is also supported; its per-answer counts
differ by at most one within each hop condition. All seven starting positions
share each program, except the final partial group when the count is not a
multiple of seven. Program, start, and random initialization are matched across
hop conditions as in the lookup tasks. Keep seed, hop list, and sample count
fixed when comparing loop budgets.

Outputs include `all_cyclic.png`, `sep_cyclic.png`, `depth_cyclic.gif`,
`accuracy_cyclic.png`, `readout_cyclic.png` for looped models, and `pca_cyclic.json`
inside the model's `cyclic/` task folder. JSON labels include `start`, `answer`,
`final_state`, `hops`, `program_id`, `instance`, `backward_rotations`,
`reflections`, `path`, and applied `operations`. The same native readout and
full-vocabulary KL diagnostics apply. A shared cyclic task structure does not
guarantee circular model activations; that is what the manifold analysis tests.

### Cyclic2: rotations only

`cyclic2` uses the same seven-position ring but only forward and backward
rotations. It includes neither reflection instructions nor reflection operations.
Programs with at least two operations begin with both directions in shuffled
order. Like `cyclic`, each prompt shows exactly the operations to execute;
underlying programs and starts remain paired across hop conditions.

```bash
python manifolds/manifold.py --model ouro --manifold cyclic cyclic2 --hops 0 1 2 4 8 --samples-per-hop 28
python manifolds/manifold.py --model standard --manifold cyclic2 --hops 0 1 2 4 8 --samples-per-hop 28
```

The same seven-class answers, balancing, feature colorings, and saved path labels
apply. `reflections` is always zero. Files use the `cyclic2` name, such as
`all_cyclic2.png`, `sep_cyclic2.png`, `depth_cyclic2.gif`, and `pca_cyclic2.json`.
Ouro/Huginn additionally retain accuracy and native loop-readout diagnostics;
standard models save manifold outputs only. Rotations commute, so this easier
variant can be solved by summing signed offsets modulo seven; it does not
establish that the model executes the operations sequentially.

All tasks use raw prompts by default. Add `--chat-template` to wrap the selected
tasks with the tokenizer's chat template; `--no-chat-template` explicitly selects
raw prompts. `cyclic2` uses a system instruction requesting one digit (0–6),
and `weekdays` requests only the weekday name. Other tasks use a short
answer-only instruction. The task becomes the user message, followed by the
assistant generation header. No `<think>` prefill or thinking-mode flag is added.

The saved `prompts` are the actual strings sent to the model. `run.chat_template`
records the boolean option and `run.prompt_format` records `chat_template` or
`raw`. Single-token answer boundaries are checked after formatting for the digit/grid
tasks; weekday names use word-level scoring and variant-aware start diagnostics.
A tokenizer needs a chat template only when the option is enabled.

Rerunning a task replaces its result folder, including old plots, JSON, GIF,
and manually created HTML. Use a different `--output` to retain earlier runs.

### Modular arithmetic: mod7

`mod7` generates expressions such as `(5+5) mod 7 = ` (target `3`) and
`(5+5-2) mod 7 = ` (target `1`). Parentheses make modulo seven apply to the
whole expression, and negative totals use residues 0–6. Only `+` and `-` are
used. Starting values are 0–6; subsequent operands are 1–6.

`--hops` selects the number of addition/subtraction operators shown, not the
number of operands. A zero-hop control looks like `(5) mod 7 = `. Each prompt
shows exactly its requested operators, without an unused suffix or an extra
instruction to select a prefix. Multi-operation programs start with one add
and one subtract in shuffled order.

```bash
python manifolds/manifold.py --model ouro --manifold mod7 --hops 0 1 2 4 8
python manifolds/manifold.py --model standard --manifold mod7 --hops 0 1 2 4 8
# Optional chat formatting (off by default):
python manifolds/manifold.py --model ouro --manifold mod7 --hops 0 1 2 4 8 --chat-template
```

The existing seed and samples-per-hop options apply. At least seven examples
per hop are required. A multiple of seven gives exactly balanced residues;
the default 100 is supported with counts differing by at most one. Underlying
operator/operand sequences and starting values are paired across hop counts.
For example, the same program can yield `(5)`, `(5+5)`, and `(5+5-2)`.

Ouro/Huginn score seven valid digits and retain native loop probability,
KL, and reciprocal-rank diagnostics, grouped by hop count. Raw prompts normally
end in a space. Where a tokenizer merges space+digit (Huginn), that separator
is moved from the prompt into the single answer token; Ouro retains the prompt
space. Chat formatting uses bare digit replies. Actual prompt strings and answer
token strings/IDs are saved, and the canonical answer boundary is checked before
inference. An answer's bare and leading-space forms both count when they are
available as single tokens. Correct-answer probability sums those token
probabilities, and reciprocal rank uses the better-ranked variant.
Standard models report final-answer accuracy by operation count.

Default feature views cover final residue, starting value, hops, and unreduced
`raw_result`, including PCA, MDS, and PCA centroids. JSON labels retain applied
operators/operands and both unreduced and modulo-seven intermediate paths.
Files go in `manifolds/results/<model>/mod7/`, following existing replacement
and manual viewer behavior. Since addition/subtraction commute when expressed
as signed operands, this task can also be solved by summing offsets; it does
not establish one reasoning step per loop.

### Age arithmetic (`age2`)

`age2` uses every starting age and answer age from 0–9. Four phrasings per
pair yield 400 prompts across 100 arithmetic problems, including ten
zero-offset controls. For example, `I am 5 years old. In 3 years, I will be`
expects `8`, while `I am 5 years old. 3 years ago, I was` expects `2`.
The fixed dataset ignores `--hops` and `--samples-per-hop`.

```bash
python manifolds/manifold.py --model ouro --manifold age2 --evolution
```

Ouro and Huginn report single-digit answer accuracy overall and by time
direction (past, future, zero), along with the usual native loop readouts.
Copying the starting age scores 10% overall. Standard models report final
accuracy overall and by time direction. The separate reference `age` task uses
prompts that state an age.

With `--evolution`, `age2` fits open natural cubic splines through the
starting-age and answer-age centroids in order from 0 to 9. It reports
linearity (the variance explained by one axis), absolute Spearman rank
correlation along that axis, curvature, and held-out distance to the curve
and the assigned centroid. Distances are scaled by the training centroids'
RMS spread. All phrasings of a start–answer pair stay in the same holdout
group. Use `--match-blocks 36` for a comparison with Qwen.

### Weekday offsets

`weekdays` deterministically generates 896 prompts. It uses eight phrasings
for every combination of offset (0–7), starting weekday, and direction
(`before` or `after`). It takes no dataset arguments. `--hops` and
`--samples-per-hop` do not change this task.

```bash
python manifolds/manifold.py --model ouro --manifold weekdays
python manifolds/manifold.py --model standard --manifold weekdays
# Opt in to chat formatting:
python manifolds/manifold.py --model ouro --manifold weekdays --chat-template
```

The phrasings include `What's 3 days after Monday?`, `3 days post Monday is`,
and `Start on Monday. Three days later is:`. Each uses singular `day` for N=1.
The prompt labels in the PCA JSON record `prompt_template`. Prompts are wrapped in the
selected tokenizer's chat template only when `--chat-template` is supplied,
using the system instruction "Return only the weekday name. No explanation or
reasoning." and an assistant generation header. No thinking prefill is added. Zero days returns the starting weekday;
offsets wrap across week boundaries. Each N has exactly 112 prompts and balanced
answers. This remains separate from the reference's descriptive `days` task.

For all models, weekday accuracy scores the **completed first answer word**,
case-insensitively and independently of surrounding whitespace. Both `Monday`
and ` Monday` count as Monday. Split names such as Huginn's `Sat` + `urday`
and `Sun` + `day` are completed before scoring. A non-weekday first word is
incorrect; the scorer does not search a later explanation for a matching day.

The original forward pass supplies the first greedy token. Only when needed,
additional cache-free forwards read the rest of the first word and its boundary,
up to eight generated tokens total. This can add inference time, typically one
or two extra forwards for a short answer. Original activation hooks are removed
before continuation, and each following example is reseeded as before, so PCA
captures and native loop readouts still refer to the original prompt. Token or
context limits and generated text/IDs are recorded for inspection.

Per-loop probability/rank diagnostics are explicitly **weekday-start proxies**:
they accept bare/space-prefixed, title/lowercase first-token variants, including
initial pieces of multi-token names. Probability is summed over distinct accepted
starts; reciprocal rank uses the best-ranked accepted start in the full
vocabulary. The class-choice metric is labeled `Weekday-start choice`. These
are not complete-word probabilities or whole-word accuracy. A prefix such as
`Sat` could continue to a different word, which word-level scoring rejects.
Final-predicted-token and KL curves keep their existing definitions.

Evaluation JSON keeps `predicted_text` as the original first token and adds
`predicted_answer`, `generated_text`, `generated_token_ids`, and
`word_completion_status`. Targets use canonical weekday names plus explicit
`target_token_ids`/`answer_token_groups`, rather than one whitespace-specific
ID. The console and accuracy plot distinguish `Weekday word accuracy` from
`Weekday-start choice`. Uniform random weekday choice is 1/7. Standard models
report the final prediction overall and by offset.

Old weekday accuracy and target-token plots used a single spelling and should
be regenerated; saved first-token predictions alone cannot recover every
multi-token answer.

With offsets 0–7, copying the input weekday scores 25% because both 0 and 7
are identity offsets. The accuracy plot and evaluation JSON show the copy
baseline overall and for each offset alongside 1/7 random choice. Marginal target counts
are balanced, but starting weekday and target are not independent; centroid
structure alone therefore does not establish correct offset computation.

Color views show the answer weekday (`day_idx`), starting weekday
(`start_day_idx`), signed offset (`offset`), and direction (`direction`) in one
shared PCA projection. Labels retain weekday names, N as `hops`, and the daily
path. Indices run Monday=0 through Sunday=6. Results go in
`manifolds/results/<model>/weekdays/`, with the existing task-folder replacement
behavior and manual viewer:

```bash
python manifolds/viewer.py manifolds/results/ouro/weekdays/pca_weekdays.json
```

## Native loop readouts

Ouro and Huginn runs now read out every completed loop by default:

- **Ouro:** the final RMSNorm, then `lm_head`. The raw last-block activation
  is not sent directly to unembedding.
- **Huginn:** its own `predict_from_latents` method, which applies normalization,
  the full attention-based coda, another normalization, and `lm_head`.

See the upstream [Ouro implementation](https://huggingface.co/ByteDance/Ouro-2.6B/blob/main/modeling_ouro.py)
and [Huginn implementation](https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/raven_modeling_minimal.py).
These use trained model components, with no fitted lens or probe.

The coda receives the entire prompt sequence at that loop. Passing only the
last token would omit its attention context. The vocabulary head is evaluated
only at the last token to avoid materializing sequence-by-vocabulary logits
for each diagnostic. Readouts do not update the recurrent trajectory or KV
cache. Their random-number state is isolated from subsequent computation.
The final loop reuses the actual final model output.

`readout_<experiment>.png` contains curves across completed loops:

1. **Correct target probability**, for reasoning tasks with known answers.
2. **Final predicted token probability:** follow the same token at every loop,
   chosen as that prompt's final-loop argmax. This token can be incorrect.
3. **KL to final:** `D_KL(p_loop || p_final)`, in nats, over the full model
   vocabulary. The final loop is zero by construction.

Probabilities are unconditional full-vocabulary probabilities, not digit-only
renormalizations. KL is calculated separately for each prompt before averaging;
it is not the KL between averaged distributions. Curves are grouped by required
hop count for reasoning tasks. Other tasks show one group and omit the target
panel. All per-example arrays, top tokens, and plotted means are stored in the
existing PCA JSON under `loop_readout`. Full logit distributions and sequence
states are discarded after each prompt; they are never saved to disk.

The probability, KL, and reciprocal-rank plots shade pointwise 95% bootstrap
intervals for their means. Resampling keeps all loops of a prompt together and
uses the shared program, graph, or board as the sampling unit when present.
For the fixed weekday grid, shading shows the 25th–75th percentile across
prompts at each loop. The curves still show means. Bounds are saved alongside
the means in `loop_readout`.

```bash
python manifolds/manifold.py --model huginn --manifold pointer_chase --loops 8 --samples-per-hop 20
# Optional: skip the extra coda/head work for a geometry-only run.
python manifolds/manifold.py --model huginn --manifold date --no-loop-readout
```

With `--capture blocks`, the readout still occurs only after each complete
loop, not after every internal block. Standard models score final answers on
`weekdays`, `age2`, and `mod7`. Rerunning replaces the selected task's result folder;
choose another `--output` to retain an earlier run.

This is a halt-and-read diagnostic: early-loop states are interpreted through
the trained final readout path. Distribution changes need not improve accuracy,
and unchanged argmax tokens can still have nonzero KL. Early-loop readouts are
not a guarantee that these states are distributed like trained final states.
Huginn incurs extra coda work for earlier loops. Temporary CPU memory includes
one last-token log-probability vector per loop, used to compute full-vocabulary KL.

Use `--label` to select another label:

```bash
python manifolds/manifold.py --model ouro --manifold geography --label country
python manifolds/manifold.py --model ouro --manifold days --label time_idx
python manifolds/manifold.py --model huginn --manifold date
python manifolds/manifold.py --model huginn --manifold date --label month --output manifolds/results_date_month
```

`date` uses prompts such as `The date is January 1`. No year is included.
`day_of_year` runs from 1 to 365, `month` from 1 to 12, and `day` from 1 to 31
as appropriate for each month. These labels are also retained in the JSON.

External datasets stream in their original order, without saving full dataset
copies. Hugging Face may store dataset metadata under `manifolds/data/`.
Internet access is required for those three experiments. Raw activations are
not cached. The training split is only the source of inputs;
there is no model training, probe fitting, or train/test experiment split.

### Reciprocal token rank

When native loop readouts are enabled, `reciprocal_rank_<task>.png` plots two
curves averaged across prompts: the correct target token (where available),
and each prompt's final-loop argmax token followed back through earlier loops.
The latter is held fixed per prompt, rather than changing to each loop's argmax.
Both use the full vocabulary, not only valid answers. The final-token curve
ends at 1; the correct-token curve need not.

Rank is `1 + number of tokens with a strictly higher score`, so ties share the
best rank in their group. Reciprocal rank is `1 / rank`: 1 for rank 1, 0.5 for
rank 2, 0.1 for rank 10. The plot reports mean reciprocal rank (MRR), averaging
per-prompt reciprocals rather than taking the reciprocal of an average rank.

The existing PCA JSON's `loop_readout` section saves per-example
`final_token_reciprocal_rank` and `target_reciprocal_rank`, plus overall and
per-hop means. Full logits and raw activations are not saved. These diagnostics
apply only to Ouro/Huginn and are omitted with `--no-loop-readout`.

## Plots and capture

```text
manifolds/results/huginn/
  days/
    all_days.png       # Every depth overlaid
    sep_days.png       # Every depth in its own panel
    depth_days.gif     # One depth per frame
    pca_days.json      # PCA points, actual prompts, labels, and run metadata
  colors/
    all_colors.png
    sep_colors.png
    depth_colors.gif
    pca_colors.json
```

Each point is one prompt's last-token activation in a shared three-dimensional
PCA basis fitted on the final captured depth by default. The PNGs and GIF use identical axes,
limits, and viewpoints, so the animation does not refit PCA between frames.
The top three explained-variance percentages appear on every figure, rounded
to one decimal place. The GIF advances one depth every half second and repeats.
Point colors show the selected label. For numeric labels, lines
connect label-conditioned means in label order; weekday lines are explicitly
closed. These lines are drawing aids, not evidence of learned circles. For
categorical labels, the overlay shows depth-colored crosses at category means
and does not connect categories in an arbitrary order. The legend samples at
most seven label values.

Choose the fitting population with `--pca-basis final|first|pooled`:

- `final` (default): fit on individual activations at the final captured depth.
- `first`: fit on individual activations at the first captured depth.
- `pooled`: fit on individual activations pooled across all captured depths.

Every depth is projected with the selected fitting population's PCA components
and mean; depths are not independently recentered. Label means are still
computed after projection. This option changes the fitting depth, not whether
activations are averaged before fitting. With loop capture, first/final refer
to the first/last recurrent-core captures, not the model's input/output layers.

```bash
python manifolds/manifold.py --model huginn --manifold date --pca-basis final
python manifolds/manifold.py --model huginn --manifold date --pca-basis first --output manifolds/results_first
python manifolds/manifold.py --model huginn --manifold date --pca-basis pooled --output manifolds/results_pooled
```

The variance percentages describe the **fitting population**, not each projected
depth. They appear on plots and in the terminal. Between-depth shifts can
dominate pooled PCA. Coordinates from separate model runs are not aligned.

`pca_<name>.json` stores `points[depth][prompt][component]` in the same shared
PCA coordinates as the figures. `depth_names` gives the capture order; `prompts`
and `labels` align with the prompt index at every depth. All reference labels
are retained, including those not used for coloring. `color_label` identifies
the plotted label. `pca.fit_mode`, `fit_depth`, and `fit_sample_count` record
the fitting population. `pca.explained_variance_ratio` retains its unrounded fractions;
`run` records the checkpoint path, loop count, capture mode, dtype, device,
token limit, and seed. No full-dimensional hidden states are included.

### PCA centroid views

Each plotted feature also gets centroid-only PCA figures:
`all_centroid_<task>_<feature>.png` overlays all depths, and
`sep_centroid_<task>_<feature>.png` shows one panel per depth. A centroid is the
mean of every prompt sharing that exact feature value, computed separately at
each depth **after** the existing shared PCA projection. PCA is not refitted.
For example, weekday `day_idx` produces seven points per depth, while
`direction` produces two. These are exact-value groups, not numerical bins.

The views use larger centroid markers, the same PCA axes, limits, camera, and
variance annotations as the individual-point views. Numeric group guides follow
feature-value order (weekday groups form a closed ring); categorical groups are
not connected by an arbitrary ordering. Only centroids are scattered, without
the original point cloud. Existing individual-point plots, PCA GIF, and MDS
views remain available.

Centroids are generated automatically for the task's selected plot features.
Use the existing `--plot-features` option to select additional features; the
primary feature is always included. No new argument is required.

```bash
python manifolds/manifold.py --model ouro --manifold weekdays
# Only the primary day_idx feature and its centroid views:
python manifolds/manifold.py --model ouro --manifold weekdays --plot-features day_idx
```

`pca_<task>.json` includes `centroids[feature]`, with sorted group `values`,
per-group `counts`, and `points[depth][feature_value][component]`. The saved
coordinates use exactly the same PCA basis as the top-level points. No raw
activations or extra centroid GIF/HTML files are written.

### MDS views

Every task also saves `all_mds_<task>.png` and `sep_mds_<task>.png`, plus the
usual feature-color variants. These use one three-dimensional metric MDS
(SMACOF) fit jointly across the selected depths, using Euclidean distances in
raw activation space. MDS does not use the PCA projection or `--pca-basis`.
Axes and camera are shared across its depth panels; orientations are arbitrary
and are not aligned to PCA axes or to other runs.

To bound MDS's quadratic cost, it uses at most 512 points: at most 64 evenly
spaced depths, with the same subset of at most 32 prompts at every selected
depth. Prompts are chosen deterministically, evenly spaced in primary-label-
sorted order. All depths are retained when there are at most 64. The plot
subtitle reports retained prompt/depth counts and normalized distance stress
(lower is better). This is a sampled view, not a projection of all prompts.
The complete PCA plots and PCA depth GIF remain unchanged.

The fit uses one initialization, seed 42, and at most 200 iterations. A single
global distance scale improves conditioning and is restored in saved coordinates;
there is no per-depth normalization or alignment. The additional `mds` section
inside `pca_<task>.json` saves points, source prompt/depth indices, sampled depth
names, stress, iteration count, and fit settings. Raw activations are not saved.
The manual viewer continues to display the full PCA coordinates.

Weekday accuracy shows paired bars overall and for offsets 0–7, pooling
before and after at each offset. The probability, KL, and reciprocal-rank
curves aggregate all 896 weekday prompts. Mod7 accuracy shows paired bars
for each operation count.

## Evolution analysis

Add `--evolution` to analyze the activations in RAM during a manifold run.

```bash
python manifolds/manifold.py --model ouro --manifold weekdays mod7 --evolution
```

Analysis uses completed loops, including when capturing every recurrent block,
or every layer for a standard model. It saves `evolution_<task>.json` and plots
in the task's result folder. The raw activations stay in RAM.

- **Evolution.** The overview shows linear CKA, centroid shifts, pairwise
  distance drift, PCA participation ratio, and TwoNN intrinsic dimension.
  Pairwise analyses use the same deterministic sample of up to 1,024 prompts
  at every depth. CKA uses up to 256 of those prompts. TwoNN includes a
  fixed 80% subsample check and a per-template range on weekdays.
- **Alignment.** Compare identity, translation, orthogonal (including
  reflection), similarity (orthogonal plus uniform scaling), and ridge affine
  maps on held-out prompt groups. The shared-map panel fits one map on the
  other transitions before scoring each held-out transition. Both panels use a
  shared PCA basis of up to 24 components fit on training prompts across
  sampled depths. The coverage panel reports how much held-out variance that
  basis retains at each depth.
- **Ring shape.** For seven-state tasks and reference `days`, report the first
  harmonic fit, axis ratio, radius, within-class spread, and residual
  participation ratio. Periodic splines show curvature at unit RMS radius.
  Shape metrics use original-space centroids. The spline preview uses the
  regular three-component PCA view.
- **Tightness.** Report held-out distance to the closest of 224 points on the
  fitted spline and distance to the assigned class centroid. Divide each
  distance by the training ring's RMS radius. The plot shows medians and 90th
  percentiles, and the JSON includes per-prompt distances. Weekdays hold out
  one wording template per fold, and generated reasoning tasks keep whole
  programs together. Weekday plots compare start and answer rings and include
  an answer ring for offsets 1–6. Mod7 and cyclic tasks compare start and answer
  rings.

### Supply the gold answer as a geometry control

Use `--with-answer` to append the gold answer and capture activations at its
last token. In chat mode the answer follows the assistant header. The flag
applies to reasoning tasks with gold answers, and `--manifold all` selects
those tasks. These runs save geometry and skip answer scoring and loop readouts.

```bash
python manifolds/manifold.py --model huginn --manifold weekdays age2 mod7 \
  --chat-template --with-answer --match-blocks 36
```

The default output is `manifolds/results_with_answer/<model>/<task>/`. For
cross-model comparisons, pass evolution JSONs with the same `--with-answer`
setting. Supplied-answer comparisons add a `with_answer/` subfolder to the
usual comparison path.

### Compare with Qwen at matched depths

Run each model with the same task prompts, seed, and `--match-blocks` value.
This flag includes the native evolution analysis and adds checkpoints at every
fourth executed transformer block. The default Qwen3-4B-Base has 36 layers.

```bash
python manifolds/manifold.py --model standard --manifold weekdays --match-blocks 36
python manifolds/manifold.py --model ouro --manifold weekdays --match-blocks 36
python manifolds/manifold.py --model huginn --manifold weekdays --match-blocks 36
python manifolds/analysis.py compare \
  manifolds/results/standard/weekdays/evolution_weekdays.json \
  manifolds/results/ouro/weekdays/evolution_weekdays.json \
  manifolds/results/huginn/weekdays/evolution_weekdays.json
```

Use one or both recurrent runs. The comparison writes three plots under
`manifolds/results/comparisons/<task>/`: geometry by relative depth, geometry
by executed blocks, and drift and alignment over the same four-block intervals.
Huginn's executed depth includes its prelude and stops at the recurrent core.
Block count is a proxy for compute. Native CKA plots remain within each model.
Mod7 and age2 retain tokenizer-specific trailing-space handling, recorded in the JSON.

For chat comparisons, add `--chat-template --output manifolds/results_chat` to
each run and pass the resulting evolution JSON files to `analysis.py compare`.
The comparison matches the ordered task prompts and labels before rendering
each checkpoint's template. All inputs to a comparison must use the same
prompt mode. Chat comparison plots go in
`manifolds/results/comparisons/<task>/chat_template/`.

## Interactive browser view

`manifold.py` saves PNG, GIF, and JSON only. Run `viewer.py` manually to create
`view_<name>.html` from a saved PCA JSON file, beside its other results.
Download the HTML from Nexus and open it in a browser. It includes Plotly and
the plotted data, so viewing requires no server, notebook, tunnel, or internet.
It is larger than the JSON because it includes the plotting library.

Drag to rotate; scroll to zoom. Use the toolbar for pan and camera reset.
Hover over a point for its prompt, all labels, and captured depth. The slider
selects a depth or **All depths**; **Play** advances through depths and **Pause**
stops playback. In the all-depths view, click legend entries to hide/show loops.
PCA axes, coordinate limits, and color ranges stay fixed; changing depth keeps
the current camera angle. The top three variance percentages appear in the title.
The feature picker lives in a responsive toolbar above the plot, outside the
Plotly canvas, so its native dropdown is not clipped by the chart. Enable
**Centroids by feature** to replace each depth's individual points with one
centroid per selected feature value. Changing the feature while enabled regroups
the centroids. Hover shows the group value and prompt count. Disable it to
restore the individual points. Both modes keep the same PCA axes, camera,
color scale, depth selection, and animation controls; no connection lines are
added.

Centroids are computed locally from saved PCA points, so the toggle also works
with older JSON files that lack a `centroids` section. No model or PCA refit is
needed, and labels containing lists (such as paths) remain excluded.

Create viewers from existing JSON files without loading a model or fitting PCA:

```bash
python manifolds/viewer.py manifolds/results/huginn/date/pca_date.json
python manifolds/viewer.py manifolds/results/huginn/days/pca_days.json manifolds/results/huginn/age/pca_age.json
```

The HTML is written beside each JSON by default. `--output` selects another
parent directory, with model and task subfolders added as usual. `--label month` can
recolor an existing date JSON using its saved month labels. Rerunning the viewer
replaces its generated HTML; it does not modify the JSON, PNGs, or GIF. Regenerate
older HTML to get the toolbar and centroid toggle without rerunning inference.

Defaults: Ouro 4 loops, Huginn 32 loops. Loop capture observes the last shared
block's raw output, before outer normalization. Huginn's prelude and coda are
not captured. `--capture blocks` captures every shared block within each loop.
Standard models capture every layer in `model.layers` or `transformer.h`;
other compatible layouts can supply `--layers-path`. Architecture boundaries
and normalization differ, so a loop is not equivalent to one ordinary layer.

```bash
python manifolds/manifold.py --model huginn --loops 16 --manifold days
python manifolds/manifold.py --model ouro --capture blocks --manifold age
python manifolds/manifold.py --model standard --model-dir /path/to/checkpoint --manifold days
```

The downloader defaults to the repository's `models/` directory. Use `--model-dir`
to reuse checkpoints elsewhere. Model inference uses local checkpoints;
Ouro/Huginn load their custom model code.

Results are grouped by model, then task, for example
`manifolds/results/ouro/cyclic2/` and `manifolds/results/standard/age/`.
Each task folder contains its PNG, GIF, and JSON files; manual HTML viewers are
written beside the JSON by default. Raw activations stay in CPU RAM and are released after each experiment
is saved. Memory scales with
`depths × prompts × hidden size × 4` bytes, plus PCA working memory; the larger
reference datasets can require several GB. Inference processes one prompt at
a time without KV caching. Progress uses `tqdm.auto`.

All output paths must stay within `manifolds/`. On a rerun, only the selected
task folder is cleared, after successful inference and immediately before saving.
Other task/model folders and older flat-layout files are untouched. Linked task
directories are rejected. Use another output parent to preserve a previous run;
model and task subfolders are added below that parent:

```bash
python manifolds/manifold.py --model huginn --manifold days --output manifolds/results_repeat
```

This writes to `manifolds/results_repeat/huginn/days/`.


### Grid navigation and feature colorings

```bash
python manifolds/manifold.py --model huginn --manifold grid --hops 0 1 2 4 8 --samples-per-hop 100
python manifolds/viewer.py manifolds/results/huginn/grid/pca_grid.json
```

`grid` displays a shuffled 5×5 board containing 25 distinct words, a starting
cell, and UP/DOWN/LEFT/RIGHT moves. A move beyond an edge leaves the position
unchanged. The model must immediately output the final cell's word; no reasoning
tokens are generated. All candidate words must be distinct single tokens under
the selected tokenizer, including at the actual answer boundary; this is checked
before inference. The vocabulary was checked with the Ouro and Huginn tokenizers.
Zero hops is a direct lookup control. Valid-answer choice accuracy has a 4%
chance baseline for Ouro/Huginn diagnostics; unrestricted next-token accuracy is also reported for those models.

Use a positive multiple of 25 examples per hop. Each board contributes one
example per destination, so destination cells and target words are exactly
balanced. Board layouts are shared across hop counts; starts and walks are
sampled separately for each hop count, conditioned on the destination. They are
not matched trajectories. The seed reproduces the dataset across models and
loop budgets. Use 25 examples per hop for a single-board pilot, then multiple
boards to check whether structure survives different word placements.

All grid files stay in `manifolds/results/<model>/grid/`. The row-colored primary views are
`all_grid.png` and `sep_grid.png`. Extra views include
`all_grid_final_col.png`, `sep_grid_final_col.png`, and corresponding start-row,
start-column, and hop-count pairs. They share exactly the same PCA coordinates,
axis limits, and camera. Grid plots omit mean-connecting lines because a grid
has two spatial dimensions. Saved coordinate labels use zero-based rows/columns;
prompts use one-based numbering. One primary depth GIF and one JSON are saved;
raw hidden states are never written to disk.

Tasks with multiple features automatically get separate color views (for example,
weekday/time, date/month/day, latitude/longitude, and cyclic answer/start/hops).
Use `--plot-features` to override the additional saved scalar features, for example:

```bash
python manifolds/manifold.py --model ouro --manifold cyclic --plot-features start hops
```

The primary feature is always included. PCA is fitted once using `--pca-basis`
(default `final`), then every feature simply recolors those points. Existing
non-grid guide lines continue to group by the primary feature across views.
The manual viewer has a color dropdown for every saved scalar label (lists such
as paths are excluded). Changing color preserves coordinates, the depth view,
and the camera. HTML is created only when running `viewer.py` explicitly.

New evaluation JSON uses generic `choice`, `choice_accuracy`, and
`choice_chance` keys for both word and digit tasks, replacing the older
`digit_choice*` names. `answer_tokens` maps actual answer text to token IDs.


## Standard baseline on a 16 GB GPU

The default standard checkpoint is Qwen3-4B-Base. Its approximately
4B parameters need about 8 GB (7.5 GiB) for BF16/FP16 weights, leaving room for
the project's single-prompt, cache-free inference. This is a memory estimate,
not a measured GPU peak. Use the existing BF16 default on supported GPUs, or
`--dtype float16` when BF16 is unavailable. FP32 weights alone are about 16 GB.

The checkpoint lives in `models/qwen3-4b-base/`; old Qwen3-8B-Base weights in
`models/standard/` are preserved and never selected by the new default. Existing
`--model-dir` arguments must point to the new folder to use 4B. Result folders
remain `manifolds/results/standard/<task>/`.

```bash
hf download Qwen/Qwen3-4B-Base --local-dir models/qwen3-4b-base
python manifolds/manifold.py --model standard --manifold weekdays
```

### Larger standard models across GPUs

Request at least two GPUs on the same node. In the active Python environment,
install Accelerate once, then use `--device-map auto` to distribute one copy of
the checkpoint across the visible GPUs. For example, with Qwen3-8B-Base
already downloaded to `/scratch0/$USER/models/standard`:

```bash
python -m pip install "accelerate==1.10.1"
python manifolds/manifold.py --model standard --manifold weekdays \
    --model-dir "/scratch0/$USER/models/standard" --device cuda --device-map auto
```

Use `--dtype float16` if either GPU lacks native BF16. The loader leaves
1 GiB free per GPU for inference tensors and requires the weights to fit on
the GPUs. It records the resulting layer placement in the run JSON. Standard
runs capture the backbone activations and save manifold artifacts.
