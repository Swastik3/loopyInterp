"""Prompt builders, in-memory depth capture, and PCA plots in one file.

Pattern: https://github.com/goodfire-ai/sae-manifold/blob/main/data.py
Only PNG plots are written. No activation or dataset caches are created.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def build_weekdays():
    """Compute a weekday: 7 starting days x 14 offsets x 3 phrasings."""
    prompts, labels = [], []
    for start, day in enumerate(DAYS):
        for offset in range(14):
            unit = "day" if offset == 1 else "days"
            for question in (
                f"What day is {offset} {unit} after {day}?",
                f"Starting on {day}, advance by {offset} {unit}. What weekday is it?",
                f"Today is {day}. What weekday will it be in {offset} {unit}?",
            ):
                prompts.append(f"Question: {question}\nAnswer:")
                labels.append(
                    {
                        "answer_day": (start + offset) % 7,
                        "start_day": start,
                        "offset": offset,
                    }
                )
    return prompts, labels


def build_days():
    """Semantic control: weekday is present in the text, unlike arithmetic."""
    times = [
        "the crack of dawn",
        "early morning",
        "late morning",
        "noon",
        "afternoon",
        "evening",
        "night",
        "midnight",
    ]
    prompts, labels = [], []
    for day_index, day in enumerate(DAYS):
        for time_index, time in enumerate(times):
            prompts.append(f"It's {time} on {day}")
            labels.append({"day_idx": day_index, "time_idx": time_index})
    return prompts, labels


def build_age():
    return [f"They are {age} years old." for age in range(1, 100)], [
        {"age": age} for age in range(1, 100)
    ]


def build_temperature():
    values = range(-30, 120)
    return [f"Today it's {value} degrees Fahrenheit outside." for value in values], [
        {"fahrenheit": value} for value in values
    ]


def build_years():
    return [f"The date is {year}." for year in range(1800, 2000)], [
        {"year": year} for year in range(1800, 2000)
    ]


# Add a builder returning (prompts, label dictionaries), then register it here.
EXPERIMENTS = {
    "weekdays": (build_weekdays, "answer_day"),
    "days": (build_days, "day_idx"),
    "age": (build_age, "age"),
    "temperature": (build_temperature, "fahrenheit"),
    "years": (build_years, "year"),
}


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = args.model_dir or HERE / "models" / args.model
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(
            f"No checkpoint at {directory}. Run bash manifolds/download_models.sh first, or supply --model-dir."
        )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu --dtype float32.")
    dtype = getattr(torch, args.dtype)
    if (
        args.device.startswith("cuda")
        and dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("This GPU does not support bfloat16; select --dtype float16.")
    options = (
        {"attn_implementation": "eager" if args.model == "ouro" else "sdpa"}
        if args.model != "standard"
        else {}
    )
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=args.model != "standard",
        use_safetensors=True,
        torch_dtype=dtype,
        **options,
    )
    expected = {"ouro": "ouro", "huginn": "huginn_raven"}.get(args.model)
    if expected and model.config.model_type != expected:
        raise ValueError(f"Expected {expected}, found {model.config.model_type}.")
    if args.model == "standard" and model.config.model_type in {"ouro", "huginn_raven"}:
        raise ValueError("Choose the recurrent model name instead of standard.")
    return model.to(args.device).eval(), tokenizer


def forward(model, name, ids, loops):
    """Use each architecture's own implementation without KV caching."""
    if name == "ouro":
        original = model.model.total_ut_steps
        try:
            model.model.total_ut_steps = loops
            return model(
                input_ids=ids,
                use_cache=False,
                exit_at_step=loops - 1,
                use_weighted_exit=False,
            )
        finally:
            model.model.total_ut_steps = original
    if name == "huginn":
        return model(
            input_ids=ids,
            num_steps=loops,
            use_cache=False,
            output_details={
                "return_logits": True,
                "return_latents": False,
                "return_head": False,
                "return_stats": False,
            },
        )
    return model(
        input_ids=ids,
        use_cache=False,
        output_hidden_states=False,
        output_attentions=False,
    )


def depth_layout(model, args):
    """Return observed blocks and one label per captured execution."""
    if args.model == "ouro":
        blocks = list(model.model.layers)
    elif args.model == "huginn":
        blocks = list(model.transformer.core_block)
    else:
        paths = (
            [args.layers_path]
            if args.layers_path
            else ["model.layers", "transformer.h"]
        )
        blocks = None
        for path in paths:
            try:
                blocks = list(model.get_submodule(path))
                break
            except AttributeError:
                continue
        if blocks is None:
            raise ValueError("Cannot find standard layers; supply --layers-path.")
    if not blocks or len({id(block) for block in blocks}) != len(blocks):
        raise ValueError("Expected a nonempty list of distinct transformer blocks.")
    if args.model == "standard":
        return blocks, [f"Layer {index + 1}" for index in range(len(blocks))]
    if args.capture == "loops":
        return [blocks[-1]], [f"Loop {loop + 1}" for loop in range(args.loops)]
    return blocks, [
        f"Loop {loop + 1}, block {index + 1}"
        for loop in range(args.loops)
        for index in range(len(blocks))
    ]


def capture_prompt(model, ids, args, blocks, depth_names):
    """Observe last-token residuals; always remove hooks, including on failure."""
    states, handles = [], []

    def observe(module, inputs, output):
        if (
            len(states) >= len(depth_names)
            or module is not blocks[len(states) % len(blocks)]
        ):
            raise RuntimeError("Unexpected block execution order or depth count.")
        residual = output[0] if isinstance(output, tuple) else output
        if (
            not isinstance(residual, torch.Tensor)
            or residual.ndim != 3
            or residual.shape[0] != 1
        ):
            raise ValueError("Expected a [1, tokens, hidden] block output.")
        states.append(
            residual[0, -1].detach().to(device="cpu", dtype=torch.float32).clone()
        )
        return None

    try:
        for block in blocks:
            handles.append(block.register_forward_hook(observe))
        with torch.inference_mode():
            output = forward(model, args.model, ids, args.loops)
            del output
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(depth_names):
        raise RuntimeError(
            f"Expected {len(depth_names)} captured depths, got {len(states)}."
        )
    return torch.stack(states).numpy()


def extract(model, tokenizer, prompts, args, blocks, depth_names):
    context = getattr(model.config, "block_size", None) or getattr(
        model.config, "max_position_embeddings", args.max_tokens
    )
    activations = None
    device = next(model.parameters()).device
    for index, prompt in enumerate(
        tqdm(prompts, desc="Capturing", unit="prompt", dynamic_ncols=True)
    ):
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ].to(device)
        if not 1 <= ids.shape[1] <= min(context, args.max_tokens):
            raise ValueError(
                f"Prompt {index} has {ids.shape[1]} tokens; shorten it or raise --max-tokens."
            )
        torch.manual_seed(args.seed + index)
        states = capture_prompt(model, ids, args, blocks, depth_names)
        if not np.isfinite(states).all():
            raise ValueError(f"Non-finite activation at prompt {index}.")
        if activations is None:
            activations = np.empty(
                (len(depth_names), len(prompts), states.shape[-1]), dtype=np.float32
            )
        activations[:, index] = states
    return activations


def plot(activations, values, label, depth_names, output, run_title=""):
    """Same PCA, limits, and viewpoint for the overlay and separate panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from sklearn.decomposition import PCA

    pooled = activations.reshape(-1, activations.shape[-1])
    if not np.any(pooled != pooled[0]):
        raise ValueError("Identical activations have no PCA structure to plot.")
    pca = PCA(
        n_components=min(3, *pooled.shape), svd_solver="randomized", random_state=42
    )
    coordinates = pca.fit_transform(pooled).reshape(*activations.shape[:2], -1)
    coordinates = np.pad(coordinates, ((0, 0), (0, 0), (0, 3 - coordinates.shape[-1])))
    print("Shared PCA explained variance:", np.round(pca.explained_variance_ratio_, 3))
    labels = np.unique(values)
    groups = [values == value for value in labels]
    means = np.stack([coordinates[:, group].mean(axis=1) for group in groups], axis=1)
    cyclic = label in {"answer_day", "start_day", "day_idx"}
    order = list(range(len(labels))) + ([0] if cyclic else [])
    palette = plt.get_cmap("tab10" if cyclic else "turbo")
    colors = palette(
        np.arange(len(labels)) % 10 if cyclic else np.linspace(0, 1, len(labels))
    )
    point_colors = np.array(
        [colors[np.searchsorted(labels, value)] for value in values]
    )
    legend_indices = np.unique(
        np.linspace(0, len(labels) - 1, min(7, len(labels))).astype(int)
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=colors[index],
            label=DAYS[int(labels[index])] if cyclic else f"{labels[index]:g}",
        )
        for index in legend_indices
    ]
    bounds = [
        (coordinates[:, :, dim].min(), coordinates[:, :, dim].max()) for dim in range(3)
    ]
    bounds = [
        (low - max((high - low) * 0.08, 1e-5), high + max((high - low) * 0.08, 1e-5))
        for low, high in bounds
    ]

    def setup(axis):
        axis.set(
            xlabel="Shared PC 1",
            ylabel="Shared PC 2",
            zlabel="Shared PC 3",
            xlim=bounds[0],
            ylim=bounds[1],
            zlim=bounds[2],
        )
        axis.view_init(elev=22, azim=-60)

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(projection="3d")
    norm = matplotlib.colors.Normalize(1, max(2, len(depth_names)))
    for index, points in enumerate(coordinates):
        axis.scatter(*points.T, color=point_colors, s=7, alpha=0.18)
        axis.plot(
            *means[index, order].T,
            color=plt.get_cmap("viridis")(norm(index + 1)),
            linewidth=1,
        )
    setup(axis)
    depth_kind = (
        "Layer"
        if depth_names[0].startswith("Layer ")
        else "Loop"
        if "," not in depth_names[0]
        else "Captured depth"
    )
    axis.set_title(f"{run_title}\n{label}: all {depth_kind.lower()}s".strip())
    figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
        ax=axis,
        label=depth_kind,
        shrink=0.6,
        pad=0.1,
        ticks=np.unique(
            np.linspace(1, len(depth_names), min(6, len(depth_names)))
            .round()
            .astype(int)
        ),
    )
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    figure.subplots_adjust(bottom=0.13)
    figure.savefig(output / "all_loops.png", dpi=160)
    plt.close(figure)

    columns = min(4, len(depth_names))
    rows = (len(depth_names) + columns - 1) // columns
    figure = plt.figure(figsize=(4.5 * columns, 4 * rows + 1))
    for index, points in enumerate(coordinates):
        axis = figure.add_subplot(rows, columns, index + 1, projection="3d")
        axis.scatter(*points.T, color=point_colors, s=10, alpha=0.65)
        axis.plot(*means[index, order].T, color="0.5", linewidth=1)
        setup(axis)
        axis.set_title(depth_names[index])
        axis.tick_params(labelsize=7)
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    if run_title:
        figure.suptitle(run_title, fontsize=11, y=0.995)
    figure.tight_layout(rect=(0, min(0.12, 0.8 / (4 * rows + 1)), 1, 0.94))
    figure.savefig(output / "separate_loops.png", dpi=140)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("ouro", "huginn", "standard"), default="ouro"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--manifold", nargs="+", choices=[*EXPERIMENTS, "all"], default=["weekdays"]
    )
    parser.add_argument("--label", help="Override the builder's default label.")
    parser.add_argument("--loops", type=int)
    parser.add_argument("--capture", choices=("loops", "blocks"), default="loops")
    parser.add_argument(
        "--layers-path",
        help="Standard model's block container, if auto-detection fails.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, help="Output root; must be within manifolds/."
    )
    args = parser.parse_args(argv)
    args.loops = (
        args.loops
        if args.loops is not None
        else {"ouro": 4, "huginn": 32, "standard": 1}[args.model]
    )
    args.dtype = args.dtype or (
        "bfloat16" if args.device.startswith("cuda") else "float32"
    )
    if (
        args.loops < 1
        or args.max_tokens < 1
        or (args.model == "standard" and args.loops != 1)
    ):
        parser.error(
            "Use positive loops/token limits; standard models require --loops 1."
        )
    root = (
        args.output or HERE / "results" / f"{args.model}-{args.loops}-{args.capture}"
    ).resolve()
    if not root.is_relative_to(HERE):
        parser.error("All outputs must stay within the manifolds directory.")
    names = (
        list(EXPERIMENTS)
        if "all" in args.manifold
        else list(dict.fromkeys(args.manifold))
    )
    jobs = []
    for name in names:
        prompts, labels = EXPERIMENTS[name][0]()
        label = args.label or EXPERIMENTS[name][1]
        if (
            not prompts
            or len(prompts) != len(labels)
            or any(label not in row for row in labels)
        ):
            parser.error(f"Invalid prompts or missing label {label!r} for {name}.")
        values = np.asarray([row[label] for row in labels], dtype=float)
        folder = root / name
        if (folder / "all_loops.png").exists() or (
            folder / "separate_loops.png"
        ).exists():
            parser.error(
                f"Plots already exist in {folder}; choose a fresh --output under manifolds/."
            )
        jobs.append((name, prompts, values, label, folder))
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args)
    if args.model == "ouro" and args.loops > model.config.total_ut_steps:
        print("Warning: Ouro was trained at fewer loops; this is an extrapolation.")
    blocks, depth_names = depth_layout(model, args)
    for name, prompts, values, label, folder in jobs:
        print(f"\n{name}: {len(prompts)} prompts; {len(depth_names)} captured depths")
        activations = extract(model, tokenizer, prompts, args, blocks, depth_names)
        folder.mkdir(parents=True, exist_ok=True)
        run_title = f"{name} | {args.model} | {args.loops} pass(es) | {args.dtype} | seed {args.seed}"
        plot(activations, values, label, depth_names, folder, run_title)
        del activations
        print(f"Saved plots to {folder}")


if __name__ == "__main__":
    main()
