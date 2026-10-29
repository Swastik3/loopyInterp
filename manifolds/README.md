# Manifold plots

One file, `manifold.py`, contains prompt builders, model loading, hooks, and PCA
plotting. It follows the prompt/label pattern in
[Goodfire's data.py](https://github.com/goodfire-ai/sae-manifold/blob/main/data.py).
Activations stay in CPU memory. Only PNG plots are saved; there are no activation
caches, dataset files, probes, or train/test splits.

From the repository root, in an activated Python 3.10-3.12 environment:

```bash
python -m pip install -r manifolds/requirements.txt
bash manifolds/download_models.sh
python manifolds/manifold.py --model ouro --manifold weekdays
python manifolds/manifold.py --model huginn --manifold weekdays
```

The download script uses two Hugging Face CLI commands. Checkpoints are saved
under `manifolds/models/`; the experiment never downloads models automatically.
Custom checkpoint code is loaded for Ouro/Huginn. Use `--model-dir` to reuse
checkpoints stored elsewhere instead of downloading another copy.

## Experiments

| Name | Prompts | Default label |
| --- | ---: | --- |
| `weekdays` | 294 arithmetic questions: start day + offset | Resulting weekday |
| `days` | 56 weekday/time-of-day descriptions, like the reference | Weekday in the prompt |
| `age` | 99 descriptions | Age, 1-99 |
| `temperature` | 150 descriptions | Fahrenheit, -30 to 119 |
| `years` | 200 descriptions | Year, 1800-1999 |

`days`, `age`, `temperature`, and `years` are concept-representation controls:
their labeled quantity appears in the prompt. `weekdays` requires computing an
answer that is not appended to the prompt. The script measures geometry, not
answer accuracy. These labels do not guarantee any particular manifold shape.

Run several experiments while loading the model once:

```bash
python manifolds/manifold.py --model ouro --manifold weekdays days age
python manifolds/manifold.py --model huginn --manifold all
```

Add another experiment by writing a builder returning `(prompts, labels)` and
registering its function and default label in `EXPERIMENTS`.

## Plots and capture

```text
manifolds/results/huginn-32-loops/weekdays/
  all_loops.png         # Every loop overlaid
  separate_loops.png    # Every loop in its own panel
```

At every captured depth, hooks observe the last prompt token. Each dot is one
prompt's raw activation, projected into a shared three-dimensional PCA basis
fitted across all captured depths. Dots are colored by the selected label; lines
connect label-conditioned means in label order. Cyclic weekday lines are closed
by the plotting code, not by a circle-detection algorithm. Line colors in the
overlay distinguish depths. Both figures use identical axes and viewpoints.

PCA explained variance is printed in the terminal. The projection can hide
structure, and shifts between loops can dominate its axes. Coordinates from
separately run models are not aligned with each other.

Defaults: Ouro 4 loops, Huginn 32 loops. Loop capture observes the last shared
block's raw output, before outer normalization. Huginn's prelude and coda are
not captured. Use `--capture blocks` for every shared block within each loop.
Standard models capture every layer in `model.layers` or `transformer.h`; other
compatible layouts can supply `--layers-path`. Architecture boundaries and
normalization differ, so a loop is not equivalent to a single ordinary layer.

```bash
python manifolds/manifold.py --model huginn --loops 16 --manifold weekdays
python manifolds/manifold.py --model ouro --capture blocks --manifold weekdays
python manifolds/manifold.py --model standard --model-dir /path/to/checkpoint --manifold weekdays
python manifolds/manifold.py --model ouro --device cpu --dtype float32 --manifold days
```

All output paths must stay within `manifolds/`. Existing plots are not replaced;
choose another run folder when repeating the same settings:

```bash
python manifolds/manifold.py --model huginn --manifold weekdays --output manifolds/results/huginn-repeat
```

The forward uses inference mode, one prompt at a time, without KV caching.
Selected states move immediately to CPU and are discarded after each experiment
is plotted. CPU RAM scales with `depths × prompts × hidden size × 4` bytes,
plus PCA working memory. Progress uses `tqdm.auto`. No pretrained weights are
bundled with this branch.
