# Manifold experiments

`manifold.py` runs three synthetic tasks and keeps raw activations in RAM.

| Task | Dataset |
| --- | --- |
| `weekdays` | Seven starting weekdays, offsets 0–7, before/after, eight phrasings. 896 prompts. |
| `mod7` | Addition/subtraction modulo seven, with configurable operation counts. |
| `age` | Every starting age and answer age 0–9, four phrasings per pair. 400 prompts. |

`age` is the age-arithmetic task previously named `age2`. New outputs use `age/`, `pca_age.json`, and `evolution_age.json`. Saved age2 JSONs can still be opened in the viewer and used in analysis comparisons.

## Run

After installing dependencies and downloading all five checkpoints, run the complete supplied-answer pipeline:

```bash
INKLING_PYTHON="$PWD/.venv-inkling/bin/python" \
  bash manifolds/run_all.sh "/scratch0/$USER/models"
```

This runs weekdays, mod7, and age sequentially on Ouro (4 loops), Huginn (32 loops), Qwen3-4B-Base, Llama-3.2-3B Base, and Inkling 2 Mini (3 loops). It collects within-loop evolution for all three recurrent models, generates comparisons for each dense baseline, creates all individual PCA viewers, and builds `manifolds/results_all/plot_viewer.html`. All runs use raw prompts with supplied answers. The shared executed-block grid ends at 28 to accommodate Llama; Qwen's native trajectory still contains all 36 layers.

`run_all.sh` uses weekday offsets −2, −1, 0, 1, and 2 (336 prompts, retaining both zero-day phrasings) and one addition/subtraction operation for mod7 (100 prompts). Age is unchanged. Standalone runs retain the full weekday dataset and default mod7 operation counts; use `--weekday-max-offset 2 --hops 1` to select the pipeline settings manually.

The optional second argument selects an output directory inside `manifolds/`. Paths may contain spaces and relative paths are resolved from your calling directory. With no arguments, models are read from the repository's `models/`. Activate the original project environment first; `PYTHON_BIN=python3.10` can select another interpreter. Point `INKLING_PYTHON` at the separate Inkling environment described below. Both environments are checked before any inference starts. Existing model/task result folders at the destination are replaced by collection. Qwen and Llama outputs remain separate, and comparison PNGs stay inside the same output parent.

```bash
INKLING_PYTHON="$PWD/.venv-inkling/bin/python" \
  bash manifolds/run_all.sh "/scratch0/$USER/models" manifolds/results_new
```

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

Omitting `--manifold`, or selecting `all`, runs all three tasks. Defaults are Ouro at four loops, Huginn at 32, Inkling at three, and standard models at one pass. Default checkpoint directories are `models/ouro-2.6b/`, `models/huginn/`, `models/inkling-2-mini/`, and `models/qwen3-4b-base/`. `--model-dir` supports custom locations and compatible older checkpoints.

`--capture loops` observes the last shared block per loop. `--capture blocks` observes every recurrent block using the loaded layer count. Standard capture observes each transformer layer, with `--layers-path` available for other layouts.

### Llama-3.2-3B Base

The download script also includes `meta-llama/Llama-3.2-3B` in `llama-3.2-3b/`. Accept Meta's model access terms at https://huggingface.co/meta-llama/Llama-3.2-3B and authenticate with `hf auth login` before downloading. To download only Llama:

```bash
hf download meta-llama/Llama-3.2-3B --local-dir "$models/llama-3.2-3b"
python manifolds/manifold.py --model standard \
  --model-dir "$models/llama-3.2-3b" \
  --manifold weekdays mod7 age --with-answer --match-blocks 28 \
  --output manifolds/results_llama_answer
```

Llama uses the existing standard-model path: one pass, one capture per transformer layer, and final-answer scoring when the answer is withheld. It has 28 layers; `--match-blocks 36` exceeds its depth. For geometry without the answer, omit `--with-answer` and use `--output manifolds/results_llama`. Use raw prompts for this base checkpoint; optional chat formatting requires a tokenizer with a chat template.

The separate output parent keeps Qwen results intact. Llama task outputs are under `manifolds/results_llama_answer/standard/<task>/`. Qwen remains the default for `--model standard` without `--model-dir`.

## Prompt formatting and scoring

Raw prompts are the default. `--chat-template` applies the tokenizer's system/user template and assistant generation header. `--with-answer` appends the gold answer and captures its last input token for geometry. To score predictions, omit `--with-answer` and use an output such as `--output manifolds/results_chat --chat-template`.

All task prompts are unfinished statements or equations whose next continuation is the answer. For example: `Three days after Monday is`, `(5+5-2) mod 7 = `, and `I am 5 years old. In 3 years, I will be `. Weekday and age variants use sentence completions rather than questions or `Answer:` cues. Chat formatting remains optional; prompt wording does not guarantee a valid next token. Rerun every model being compared after changing prompt templates so their ordered examples match.

Weekdays and age use fixed datasets and ignore `--hops` and `--samples-per-hop`. Weekday offsets wrap modulo seven. Age uses signed offsets from −9 to 9 with answer ages 0–9. Both include zero offsets and aggregate readouts over prompts.

Mod7 shows exactly the requested number of additions/subtractions, with starts 0–6 and operands 1–6. `(5+5-2) mod 7 = ` expects `1`. Defaults are `--hops 1 2 4 8 --samples-per-hop 100 --seed 42`. Counts can be 0–9 and require at least seven samples each. Multiples of seven give balanced residues. Programs and starts are paired across counts. Readouts are grouped by count.

Final predictions are scored on Ouro, Huginn, and standard models when the answer is withheld. Inkling currently produces geometry only. Digit scoring accepts equivalent bare and leading-space single-token variants, with tokenizer-specific separator handling recorded in metadata. Weekday scoring completes the first answer word and accepts whitespace/case variants. Its probability and rank diagnostics use accepted weekday-start tokens. Valid-answer choice selects among allowed answers by summed token probability.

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

To compare Llama with the recurrent models, all inputs must use `--match-blocks 28`. Existing 36-block runs need to be rerun on the 28-block grid. With matching Ouro and Huginn runs saved under `manifolds/results_answer/`:

```bash
for task in weekdays mod7 age; do
  python manifolds/analysis.py compare \
    "manifolds/results_llama_answer/standard/$task/evolution_$task.json" \
    "manifolds/results_answer/ouro/$task/evolution_$task.json" \
    "manifolds/results_answer/huginn/$task/evolution_$task.json"
done
```

Comparison analysis accepts any standard baseline. Existing Qwen comparison paths are unchanged; other baselines add their checkpoint folder name, for example `manifolds/results/comparisons/weekdays/llama-3.2-3b/with_answer/`.

Pass `--output manifolds/<run>/comparisons/<task>/<baseline>` to `analysis.py compare` to keep comparison PNGs alongside a particular run. The directory must stay within `manifolds/`. The complete pipeline uses this option so its dashboard gallery includes its comparison plots.

## Viewer

```bash
python manifolds/viewer.py manifolds/results_answer/huginn/age/pca_age.json
```

The viewer manually exports self-contained HTML beside the JSON. Rotate, zoom, change depth or feature, and toggle centroids with its controls. NumPy and Plotly are required. The viewer also accepts earlier JSONs.

## Whole-results plot dashboard

Generate the dashboard manually after collecting results:

```bash
python manifolds/plot_viewer.py manifolds/results_answer
```

Open `manifolds/results_answer/plot_viewer.html` in a browser. It recursively loads evolution JSONs and builds interactive geometry, dimension, drift/alignment, CKA, spline/curvature, and topology plots. Choose a task, compatible dataset/condition, models, feature, and depth view. It includes a gallery of saved plots, including existing comparison and readout images under the supplied folder. Comparisons are generated directly from JSON; running `analysis.py compare` first is unnecessary.

The HTML embeds Plotly and all metrics, so interactive plots work offline. Gallery images normally remain linked to their files; use `--embed-images` for a larger HTML that also includes the images. `--output /path/to/plots.html` chooses a different filename. The existing `viewer.py` remains the individual PCA point-cloud viewer.

Large exports keep each run and image in a separate data block. Task menus initialize from a small index, metrics load for the selected task, and embedded gallery image sources load on demand. This also supports exports larger than the JavaScript engine's single-string limit. A loading message appears during startup, and script errors are displayed in the page.

In the within-loop comparison, Ouro, Huginn, and Inkling each have an independent Play/Pause button. Playback advances once per second and cycles from the final saved loop back to loop one. Moving a slider pauses its model. Changing the task, condition, or depth view pauses playback; deselecting a model pauses that model. Feature and plot selections can change while playback continues.

Keyboard steps in this view are **← / → for Ouro**, **↓ / ↑ for Huginn**, and **[ / ] for Inkling** (previous / next loop). A step pauses only that model and wraps at either end. Shortcuts leave focused inputs, sliders, dropdown menus, and editable text alone, and apply only to selected models with within-loop data.

Within-loop metric plots keep the same y-axis limits during playback and manual stepping. Limits cover every saved loop of the selected recurrent models and the selected dense baselines, including dashed summary curves. Per-model spline coordinate axes and curvature color scales also stay fixed across loops. Changing the task, feature, plot family, selected models, or axis mode recomputes the limits.

Within-loop **Geometry** has a **Mean over loops** toggle. Each recurrent model's metric is averaged across all saved loops at corresponding local block positions, ignoring missing/nonfinite values; dense-model curves stay unchanged. This averages the saved metrics, not activations. Curvature is the mean of the per-loop median curvature, and distance summaries average the per-loop median and p90 separately. The existing y-axis limits remain fixed across single-loop and mean views. Playback pauses and individual loop controls hide while the mean is displayed; turning it off restores the selected loops.

For the within-loop comparison, add `--within-loop-evolution` to each recurrent collection command. This implies `--evolution` and analyzes every core block of every loop, captured in the same forward pass. Each recurrent model gets an independent slider selecting its saved loop, compared against the dense model's full layer trajectory. Ordinary PCA plots, native loop metrics, and loop readouts keep their original checkpoints. Raw activations remain in CPU RAM; collecting all core blocks increases CPU memory and analysis time. Only metrics and projected curves are saved.

```bash
python manifolds/manifold.py --model ouro --model-dir "$models/ouro-2.6b" \
  --loops 4 --manifold weekdays mod7 age --with-answer \
  --match-blocks 36 --within-loop-evolution --output manifolds/results_answer
python manifolds/manifold.py --model huginn --model-dir "$models/huginn" \
  --loops 32 --manifold weekdays mod7 age --with-answer \
  --match-blocks 36 --within-loop-evolution --output manifolds/results_answer
python manifolds/manifold.py --model standard --model-dir "$models/qwen3-4b-base" \
  --manifold weekdays mod7 age --with-answer \
  --match-blocks 36 --output manifolds/results_answer
python manifolds/plot_viewer.py manifolds/results_answer
```

Relative depth scales each native trajectory by its own checkpoint count. Executed-block comparison requires identical four-block grids. Within-loop comparison can use fractional loop/pass depth or local block counts; local counts restart at one and exclude Huginn's prelude. Hover labels retain Huginn's global executed-block offset. One-block transitions are measured within each selected loop without crossing loop boundaries. Their alignment bases and maps are fitted separately for each trajectory. Shared map errors therefore describe transfer between intervals of that trajectory, rather than transfer across loops. CKA remains within-model, and each model's spline coordinates use its own display PCA basis.

Only matching ordered examples, labels, seeds, prompt mode, and supplied-answer setting are grouped for comparison. Older evolution JSONs support their existing views; missing within-loop data requires recollection and is never inferred from PCA coordinates. Legacy files without comparison fingerprints are isolated for individual viewing.

## GPU memory

Qwen3-4B-Base uses about 8 GB for BF16/FP16 weights, plus inference memory depending on input length. Use `--dtype float16` when BF16 is unavailable. For larger standard models across GPUs, install Accelerate and use `--device cuda --device-map auto`. Inference handles one prompt at a time without KV caching.


## Inkling 2 Mini

The download script includes `thinkingmachines/Inkling-2-Mini` in `models/inkling-2-mini/`. Use `--model inkling`. The released checkpoint runs three passes through layers 7–18, after six prelude layers and before six coda layers. Native captures are the last core layer in each pass. Block capture observes all 12 core layers per pass. Matched depth includes the prelude and excludes the coda (42 available executed layers). Capture records the returned partial block sum, not a conventional cumulative residual stream; this distinction is saved in metadata.

Use a separate Python 3.11–3.12 environment: Transformers 5.25.0 requires Python 3.11 or newer, while the original project environment can remain on Python 3.10. `requirements-inkling.txt` pins Transformers 5.25.0, which includes `Inkling2LoopForConditionalGeneration`, and installs the capture, analysis, and plotting dependencies. Create the environment with `python3.11` explicitly; an environment created by Python 3.10 stays on 3.10 even after loading a newer module. On Nexus, deactivate any current environment, use `module avail Python3` to find a Python 3.11+ module, then load it before creating the new environment. Keep the original Ouro/Huginn environment unchanged:

```bash
python3.11 -m venv .venv-inkling
source .venv-inkling/bin/activate
python -m pip install -r manifolds/requirements-inkling.txt
python manifolds/manifold.py --model inkling \
  --model-dir "/scratch0/$USER/models/inkling-2-mini" \
  --manifold weekdays mod7 age --with-answer --loops 3 \
  --match-blocks 28 --within-loop-evolution --output manifolds/results_all
```

The Hugging Face loader dequantizes the released NVFP4/MXFP8 checkpoint. It can therefore require roughly 53 GB for BF16 weights before runtime/loading overhead. Allocate generous host RAM (96–128 GB recommended for this path). Default placement budgets are `--inkling-gpu-memory 12GiB --inkling-cpu-memory 64GiB`; these are placement limits, not scheduler RAM allocations. CPU/disk offloading is enabled automatically with CUDA. This is module offloading, not selective expert caching. Actual speed and 16 GB GPU operation require a hardware smoke run; neither has been validated here. GGUF/llama.cpp expert caching is a different backend and is not used by this capture adapter.

Inkling currently produces geometry outputs only, including native, matched and within-loop evolution, and supports supplied-answer or withheld-answer prompts. Accuracy and native intermediate coda readouts are not implemented: the coda consumes multiple block states, so applying only the vocabulary head would be incorrect. Its normal backbone still executes the native coda once; no vocabulary logits are allocated for geometry. `--loops` is restricted to three for the released checkpoint.

`run_all.sh` includes Inkling, its PCA viewers and four-model comparisons. Return to the original project environment, then set `INKLING_PYTHON="$PWD/.venv-inkling/bin/python"` when running it. All five checkpoints must be present. Before any model runs, the script checks Python 3.11+ and the Inkling class plus Torch, Accelerate, NumPy, SciPy, scikit-learn, Matplotlib, Plotly, and tqdm in that interpreter. If `INKLING_PYTHON` is unset, it checks the selected project interpreter instead; the original pinned environment will fail this check. Allocate the host RAM required above before launching the whole pipeline. The dashboard recognizes Inkling as recurrent and includes loop selection, playback, mean-over-loops geometry, and fixed scales. Existing exported HTML files require regeneration to add new Inkling results.

Sources: https://huggingface.co/docs/transformers/main/model_doc/inkling2_loop and https://huggingface.co/thinkingmachines/Inkling-2-Mini.
