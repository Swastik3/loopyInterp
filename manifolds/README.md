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
bash manifolds/download_models.sh
python manifolds/manifold.py --model ouro --manifold all
python manifolds/manifold.py --model huginn --manifold days
```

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
reasoning tasks below also measure final-answer accuracy. Neither assumes
that a manifold exists.

## Multi-hop reasoning

Two tasks require a single digit as the target next token:

- `pointer_chase`: a shuffled table defines `next(0)` through `next(19)`.
  Starting from a state, follow `next` the requested number of times.
- `relation_chain`: shuffled tables define `red` and `blue`. Starting from a
  state, apply the requested prefix of a displayed operation sequence.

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
range from 0 through 9; zero is a direct-answer control. `--samples-per-hop`
must be a positive multiple of 20. Every graph uses all 20 starting states,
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

Each reasoning task also saves `accuracy_<task>.png`. It distinguishes strict
**unrestricted next-token accuracy** from **digit-only choice accuracy**, which
selects the highest-logit token among 0–9. The latter isolates reasoning from
answer-format mistakes; it is not unrestricted generation accuracy. Uniform
random digit choice scores 10%. Scores, probabilities, answer-token IDs, and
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

## Native loop readouts

Ouro and Huginn runs now read out every completed loop by default:

- **Ouro:** the final RMSNorm, then `lm_head`. The raw last-block activation
  is not sent directly to unembedding.
- **Huginn:** its own `predict_from_latents` method, which applies normalization,
  the full attention-based coda, another normalization, and `lm_head`.

See the upstream [Ouro implementation](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/modeling_ouro.py)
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

```bash
python manifolds/manifold.py --model huginn --manifold pointer_chase --loops 8 --samples-per-hop 20
# Optional: skip the extra coda/head work for a geometry-only run.
python manifolds/manifold.py --model huginn --manifold date --no-loop-readout
```

With `--capture blocks`, the readout still occurs only after each complete
loop, not after every internal block. Standard models keep final-answer scoring
but do not receive these loop-specific diagnostics. Existing plots are protected;
choose another `--output` when rerunning an experiment.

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

## Plots and capture

```text
manifolds/results/huginn/
  all_days.png         # Every depth overlaid
  sep_days.png         # Every depth in its own panel
  depth_days.gif       # One depth per frame, advancing in capture order
  pca_days.json        # PCA points, prompts, labels, and run metadata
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
The interactive view displays individual points without the static plots' mean lines.

Create viewers from existing JSON files without loading a model or fitting PCA:

```bash
python manifolds/viewer.py manifolds/results/huginn/pca_date.json
python manifolds/viewer.py manifolds/results/huginn/pca_days.json manifolds/results/huginn/pca_age.json
```

The HTML is written beside each JSON by default. `--output` selects another
parent directory, with model subfolders added as usual. `--label month` can
recolor an existing date JSON using its saved month labels. Existing HTML is
protected, so choose a different `--output` when regenerating a viewer.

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

The downloader saves checkpoints under `manifolds/models/`. Use `--model-dir`
to reuse checkpoints elsewhere. Model inference uses local checkpoints;
Ouro/Huginn load their custom model code.

Results are grouped by model (`results/ouro/`, `results/huginn/`, or
`results/standard/`), with flat PNG, GIF, and JSON files inside each model folder.
Manually generated HTML viewers also live in these model folders.
No per-experiment subdirectories are created. Raw activations stay in CPU RAM and are released after each experiment
is saved. Memory scales with
`depths × prompts × hidden size × 4` bytes, plus PCA working memory; the larger
reference datasets can require several GB. Inference processes one prompt at
a time without KV caching. Progress uses `tqdm.auto`.

All output paths must stay within `manifolds/`. Existing results are protected;
models use separate folders automatically. Use another output parent for a
repeated run; the model subfolder is also added below that parent:

```bash
python manifolds/manifold.py --model huginn --manifold days --output manifolds/results_repeat
```

This writes to `manifolds/results_repeat/huginn/`.
