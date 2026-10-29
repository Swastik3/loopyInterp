# Word-wrap manifolds across recurrent loops

For the shared experiment framework, weekday arithmetic, and standard-transformer
comparisons, see [WEEKDAYS.md](WEEKDAYS.md). Both tasks use the same collection
engine in `base.py` and geometry helpers in `geometry.py`. This page documents
the word-wrap-specific preparation, measurements, and interventions.

This experiment studies how Ouro and Huginn represent character position as the
same transformer blocks run repeatedly. It adapts the character-count geometry
experiment in [Anthropic's paper](https://transformer-circuits.pub/2025/linebreaks/index.html)
([archival HTML](https://arxiv.org/html/2601.04480v1)).

The task is continuation of ordinary prose with an **implicit** line-width limit.
There is no instruction, chat template, or printed width. Prose is greedily wrapped
at word boundaries. The model receives the correct wrapped text under teacher
forcing; this isolates internal representations from errors in generated prose.

This is an open-model adaptation of the counting, geometry, and subspace-ablation
experiments. Anthropic used Claude 3.5 Haiku and a private feature dictionary. Its
complete attribution graphs, dictionary features, and attention-head circuit are
outside the scope of this code. Similar-looking PCA curves do not establish the
same mechanism or successful word wrapping.

## Setup and downloads

Run commands from the repository root, using Python 3.10–3.12 and Bash (Linux,
WSL, or Git Bash). Create a fresh virtual environment to avoid incompatible
preinstalled Torch, torchvision, and Transformers packages.

```bash
python -m venv .venv
source .venv/bin/activate                 # Git Bash on Windows: source .venv/Scripts/activate
python -m pip install -r manifolds/requirements.txt
bash download_models.sh
```

Install the appropriate CUDA-enabled **Torch 2.6.0** build first if needed; the
requirements preserve that version. CPU inference is supported but slow. Both
models need their custom Python implementation, so collection explicitly loads
local code using `trust_remote_code=True`. Downloading alone executes no model
code.

`download_models.sh` runs two `hf download` commands, saving
`ByteDance/Ouro-1.4B` to `models/ouro` and `tomg-group-umd/huginn-0125` to
`models/huginn`. The `hf` CLI is provided by the `huggingface-hub` dependency.
Hugging Face handles caching and resumable downloads. The models use their current
default revisions; no custom download manifest is required.

Models occupy several GB on disk; a float32 checkpoint can be larger than its
bfloat16 inference copy. Huginn parameters alone need roughly 7 GB in memory at
bfloat16. Its full sequence logits, attention, and working memory need additional space.
Use a larger GPU or CPU RAM for Huginn. The code uses one unpadded example at a
time and disables the KV cache. Compact collection is the default: it accumulates training-only count sums in
float64 and writes `count_summary.npz`, plus position labels and newline behavior.
Its activation storage scales with `loops × populated_count_bins × hidden_size`,
independent of the number of examples. Count manifolds, PCA/SVD, subspace angles,
behavior, metadata baselines, and the fitted bases for causal ablations remain
available. It does not retain individual residuals, so residual probes (including
the count-subspace probe) and raw token trajectories are explicitly unavailable.

Use `--save-all-states` to preserve every sampled residual as float32 NPY shards:

```bash
bash manifolds/run_word_wrap.sh ouro data/wordwrap_wikitext.jsonl results/ouro-full --save-all-states
```

For direct collection, append the same flag to `python -m manifolds.collect`.
Full-state disk use grows as `examples × loops × sampled_positions × hidden_size × 4`
bytes. Estimate storage before a full-width sweep. Analysis loads one loop's
selected positions into RAM at a time.

Compact mode fixes `--min-lines` (default 2), `--max-count` (150), `--seed` (42),
and `--test-fraction` (0.25) during collection. Supply matching values to analysis;
a mismatch raises an error. The split is chosen from source documents before
inference and stored with the run. Rank and minimum count-bin sample thresholds
can still be changed later. Full-state runs allow changing all analysis settings.

## Small pipeline check

The bundled corpus contains ten synthetic passages. It checks the pipeline and is
too small to support research conclusions.

```bash
bash manifolds/prepare_word_wrap.sh
bash manifolds/run_word_wrap.sh ouro
bash manifolds/run_word_wrap.sh huginn
```

Preparation writes `data/wordwrap_smoke.jsonl` once at widths 20, 40, and 60.
The run wrapper reuses this file, with a maximum of 64 sampled token endpoints per
example and a 512-token limit. It never creates or overwrites a dataset.
Progress bars automatically select terminal or notebook display during collection,
analysis, and optional interventions. Outputs go to `results/wordwrap-<model>/`. Supply a
new output directory for another run:

```bash
LOOPS=16 bash manifolds/run_word_wrap.sh huginn data/wordwrap_smoke.jsonl results/huginn-16
```

## Prepare WikiText

With your Python environment activated, run this from the project root:

```bash
bash manifolds/setup_wikitext.sh
```

The script uses the Hugging Face CLI and PyArrow from the requirements, downloads only WikiText-2's
raw training shard, and creates `data/wikitext_prose.jsonl`. PyArrow is needed only
for conversion. Once preparation finishes, run the experiment separately:

```bash
bash manifolds/prepare_word_wrap.sh data/wikitext_prose.jsonl data/wordwrap_wikitext.jsonl
bash manifolds/run_word_wrap.sh ouro data/wordwrap_wikitext.jsonl results/ouro-wikitext
bash manifolds/run_word_wrap.sh huginn data/wordwrap_wikitext.jsonl results/huginn-wikitext
```

The converter identifies
article boundaries, removes heading rows and common list/table markup, repairs
WikiText punctuation markers such as `@-@`, and samples one passage per article.
Defaults are 200 passages, 600–1,000 characters each, with seed 42. It preserves
article titles and the dataset source URL in the JSONL, and refuses to overwrite
an existing output file. These passages are still an encyclopedia-domain corpus;
the conversion does not claim to restore every detail of the original Wikipedia
formatting. [WikiText dataset and licensing](https://huggingface.co/datasets/Salesforce/wikitext).

## Research run

Provide a UTF-8 `.txt` corpus with blank lines between documents, or a `.jsonl`
file with one `{"id": "source-id", "text": "document prose"}` object per line.
Use independent source documents, not adjacent fragments of the same article.
Whitespace is normalized before wrapping. Duplicate normalized retained passages
share an identity and are deduplicated. Document IDs are content hashes, so all
width variants stay together in the train/test split.

The default width sweep follows the paper: **15, 20, …, 150** characters. The
paper's exact corpus and some sampling details are unavailable; the following are
explicit choices of this adaptation.

```bash
python -m manifolds.data --corpus /path/to/prose.jsonl --output results/data.jsonl \
    --widths 15:150:5 --max-documents 200 --max-characters 1200 --seed 42

python -m manifolds.collect --model ouro --model-dir models/ouro \
    --dataset results/data.jsonl --output results/ouro-4/states \
    --loops 4 --device cuda --dtype bfloat16 --max-positions 64 --max-tokens 512 --save-all-states

python -m manifolds.analyze --run results/ouro-4/states \
    --output results/ouro-4/analysis --rank 5 --min-lines 2 --seed 42

python -m manifolds.collect --model huginn --model-dir models/huginn \
    --dataset results/data.jsonl --output results/huginn-32/states \
    --loops 32 --device cuda --dtype bfloat16 --max-positions 64 --max-tokens 512 --save-all-states

python -m manifolds.analyze --run results/huginn-32/states \
    --output results/huginn-32/analysis --rank 5 --min-lines 2 --seed 42
```

Use `--device cpu --dtype float32` for CPU inference. A context exceeding
`--max-tokens` or the model's limit raises an error; the collector never silently
truncates and relabels a sequence. Shorten the source passages or raise the token
limit to address this. An optional `--max-examples` applies a prefix of the dataset
for debugging. For scientific runs, include enough distinct documents after that
limit; analysis requires at least four.

## What is measured

1. **Character labels.** Fast-tokenizer character offsets locate each token's
   endpoint in the original text. Count includes spaces and the current token.
   Requested width, realized previous-line length, characters remaining, and
   completed-line count are separate variables. Special tokens and tokens
   containing newlines are excluded from geometry. Long words remain whole and
   can exceed the width.
2. **Behavior.** At observed word endpoints, logits at position `t` predict the
   newline event after `t`. Newline probability sums all non-special tokens whose
   decoded text starts with `\n`, including merged newline-plus-text tokens.
   Top-1 event accuracy, newline recall, space recall, balanced accuracy, and an
   always-space baseline are reported on held-out documents. This is next-token
   behavior under teacher forcing, not whole-document generation accuracy.
3. **States.** A removable forward hook captures the output of the last shared
   transformer block once per complete loop. For Ouro this is before its outer
   loop-boundary RMSNorm; for Huginn it is after the recurrent core and before the
   terminal normalization/coda. This raw residual location is held fixed across
   loops within a model. The two architectures have different normalization and
   injection schemes; compare their trends without treating coordinates as shared.
4. **Geometry.** Residuals are averaged by character count on training documents,
   then PCA/SVD is applied to these equally weighted count means. A single PCA
   basis fitted to pooled training count means gives consistent axes for loop
   trajectories. Loop offsets can dominate this shared projection; use the saved
   per-loop means/bases and spectra alongside the plot. Rank-five subspaces are
   compared by mean principal angles. Participation ratio describes the spectrum
   of count means; it is not an intrinsic-dimension estimate. Means pool widths
   and previous-line lengths, so they describe marginal count-associated geometry.
   Repeat with width-stratified datasets to test whether these variables confound
   a discovered curve.
5. **Probes.** Standardization and ridge fitting use training documents only;
   evaluation uses held-out documents. Probes predict character count, characters
   remaining, and realized previous-line length. Metadata-only probes (token
   position, tokens in line, completed lines, observed previous-line length) are
   reported as descriptive baselines. Their previous-length target is partly
   supplied as input, so that baseline is not a discovery about model computation.

Each loop is captured in a **single forward pass** at the requested total depth.
Huginn's recurrent initialization is seeded once per example. Increasing its
total depth does not reset initialization at intermediate loops. Ouro was trained
at four loops; depths above four are extrapolation conditions.

## Explore saved results

Open [explore_word_wrap.ipynb](explore_word_wrap.ipynb) in JupyterLab after a completed run.
Compact runs skip residual-probe and raw-state plots with an explanatory message.
Set RUN_DIR to the result folder, then run the cells in order. The notebook shows
newline behavior, held-out probes, count geometry, subspace angles, and individual
token trajectories. Optional paths enable another-run comparisons and saved
intervention results. It reads saved arrays without loading model weights and
uses the existing NumPy and Matplotlib dependencies.

## Causal ablation

The intervention command uses training-fitted count subspaces and held-out
documents only. It mean-ablates the selected subspace at one specified loop and
compares behavior with the unchanged model and equal-rank random orthonormal
subspaces. See `python -m manifolds.intervene --help` for arguments. Random
subspaces match rank; actual removed norms must also be inspected before making
claims about specificity.

```bash
python -m manifolds.intervene --model ouro --model-dir models/ouro \
    --dataset results/data.jsonl --analysis results/ouro-4/analysis \
    --output results/ouro-4/intervention-loop-2 --loop 2
```

## Outputs and checks

Collection writes `run.json` and `index.jsonl`, plus `count_summary.npz` in compact
mode or one NumPy state shard per example with `--save-all-states`. `run.json` records model provenance, dataset SHA-256, versions,
sampling, depth, and seed. Failed/interrupted runs remain unusable by analysis;
use a new directory when retrying. Analysis writes:

- `metrics.json`: held-out behavior, probe scores, splits, spectra summaries, and
  loop-to-loop subspace angles;
- `count_manifolds.png`: count-mean curves in the shared PCA basis;
- `loop_metrics.png`: subspace angles, held-out probes, and cumulative spectra;
- `count_subspace_loop_*.npz`: training-fitted bases, centers, means, and count bins;
- `shared_pca.npz`: the shared projection and its center.

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic inputs and toy models and never download checkpoint weights.
Validation against the pinned upstream implementations is documented in
`VALIDATION.md`. Run actual pretrained checkpoints and inspect their behavior
before drawing conclusions about counting manifolds.
