"""Prompt builders, in-memory depth capture, and PCA plots in one file.

Pattern: https://github.com/goodfire-ai/sae-manifold/blob/main/data.py
Save PNG/GIF plots and PCA coordinates as JSON. Raw activations stay in RAM.
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def stream_dataset(name, *configs):
    """Read reference datasets in source order without materializing them on disk."""
    from datasets import load_dataset

    return load_dataset(
        name, *configs, split="train", streaming=True, cache_dir=str(HERE / "data")
    )


def build_colors():
    prompts, labels = [], []
    for index, row in enumerate(stream_dataset("burkelibbey/colors")):
        if index % 10:
            continue
        code = row["color"]
        digits = code.lstrip("#")
        rgb = [int(digits[start : start + 2], 16) / 255 for start in (0, 2, 4)]
        hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
        if not (0.2 <= lightness <= 0.8 and 0.2 <= saturation <= 0.8):
            continue
        prompts.append(f"The hex code {code} is for the color")
        labels.append(
            {"hex": code, "hue": hue, "lightness": lightness, "saturation": saturation}
        )
    return prompts, labels


def build_days():
    """The reference's 7 weekdays by 8 times of day."""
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
            labels.append(
                {"day": day, "day_idx": day_index, "time": time, "time_idx": time_index}
            )
    return prompts, labels


def build_date():
    """Every month/day in a non-leap year, in calendar order; no year in prompts."""
    months = [
        ("January", 31),
        ("February", 28),
        ("March", 31),
        ("April", 30),
        ("May", 31),
        ("June", 30),
        ("July", 31),
        ("August", 31),
        ("September", 30),
        ("October", 31),
        ("November", 30),
        ("December", 31),
    ]
    prompts, labels = [], []
    for month, (month_name, length) in enumerate(months, start=1):
        for day in range(1, length + 1):
            prompts.append(f"The date is {month_name} {day}")
            labels.append(
                {
                    "day_of_year": len(prompts),
                    "month": month,
                    "month_name": month_name,
                    "day": day,
                }
            )
    return prompts, labels


def build_age():
    return [f"They are {age} years old. " for age in range(1, 100)], [
        {"age": float(age)} for age in range(1, 100)
    ]


def build_temperature():
    values = range(-30, 120)
    return [f"Today it's {value} degrees Fahrenheit outside" for value in values], [
        {"fahrenheit": float(value), "celsius": (value - 32) * 5 / 9}
        for value in values
    ]


def build_geography():
    prompts, labels = [], []
    for index, row in enumerate(stream_dataset("jamescalam/world-cities-geo")):
        if index % 3:
            continue
        prompts.append(
            f"The geographical coordinates latitude {row['latitude']} "
            f"and longitude {row['longitude']} are in the country of"
        )
        labels.append(
            {
                key: row[key]
                for key in ("latitude", "longitude", "country", "region", "continent")
            }
        )
    return prompts, labels


def build_years():
    # Match the reference's actual exclusive endpoint, including its 1999 omission.
    return [f"The date is {year}" for year in range(1800, 1999)], [
        {
            "year": float(year),
            "decade_digit": float(year % 10),
            "decade": float((year % 100) // 10),
        }
        for year in range(1800, 1999)
    ]


def build_formality():
    prompts, labels = [], []
    for row in stream_dataset("osyvokon/pavlick-formality-scores"):
        text = row["sentence"]
        if not text or len(text.strip()) < 3:
            continue
        prompts.append(text.strip())
        labels.append({"formality": float(row["avg_score"])})
        if len(prompts) == 1000:
            break
    return prompts, labels


# Add a builder returning (prompts, label dictionaries), then register it here.
EXPERIMENTS = {
    "colors": (build_colors, "hue"),
    "age": (build_age, "age"),
    "temperature": (build_temperature, "fahrenheit"),
    "geography": (build_geography, "continent"),
    "days": (build_days, "day_idx"),
    "date": (build_date, "day_of_year"),
    "years": (build_years, "year"),
    "formality": (build_formality, "formality"),
}


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = args.model_dir or HERE.parent / "models" / args.model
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


def plot(
    activations,
    prompts,
    sample_labels,
    label,
    depth_names,
    output,
    name,
    run,
    *,
    pca_basis="final",
):
    """Share one PCA basis, limits, and viewpoint across all saved views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    from sklearn.decomposition import PCA

    pooled = activations.reshape(-1, activations.shape[-1])
    fit_points = {
        "pooled": pooled,
        "first": activations[0],
        "final": activations[-1],
    }[pca_basis]
    if not np.any(fit_points != fit_points[0]):
        raise ValueError(
            f"Identical {pca_basis} fitting activations have no PCA structure to plot."
        )
    pca = PCA(
        n_components=min(3, *fit_points.shape), svd_solver="randomized", random_state=42
    )
    pca.fit(fit_points)
    # transform uses the same fitted mean and components at every depth.
    coordinates = pca.transform(pooled).reshape(*activations.shape[:2], -1)
    coordinates = np.pad(coordinates, ((0, 0), (0, 0), (0, 3 - coordinates.shape[-1])))
    variance = np.pad(pca.explained_variance_ratio_, (0, 3 - pca.n_components_))
    variance_text = f"PCA explained variance ({pca_basis} fit): " + " | ".join(
        f"PC {index + 1}: {value:.1%}" for index, value in enumerate(variance)
    )
    print(variance_text)
    run_title = (
        f"{name} | {run['model']} | {run['loops']} pass(es) | "
        f"{run['dtype']} | seed {run['seed']}"
    )
    values = np.asarray([row[label] for row in sample_labels])
    # String labels (countries, continents, HEX codes) are categorical.
    categorical = values.dtype.kind not in "iuf"
    labels, indices = np.unique(values, return_inverse=True)
    groups = [indices == index for index in range(len(labels))]
    means = np.stack([coordinates[:, group].mean(axis=1) for group in groups], axis=1)
    cyclic = label in {"day", "day_idx"}
    order = list(range(len(labels))) + ([0] if cyclic else [])
    palette = plt.get_cmap("tab10" if cyclic else "tab20" if categorical else "turbo")
    colors = palette(
        np.arange(len(labels)) % 10 if cyclic else np.linspace(0, 1, len(labels))
    )
    point_colors = colors[indices]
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
            label=(
                str(labels[index])
                if categorical
                else DAYS[int(labels[index])]
                if cyclic
                else f"{labels[index]:g}"
            ),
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

    def title(figure):
        figure.suptitle(f"{run_title}\n{variance_text}", fontsize=11, y=0.99)

    def draw_depth(axis, index):
        points = coordinates[index]
        axis.scatter(*points.T, color=point_colors, s=10, alpha=0.65)
        if not categorical:
            axis.plot(*means[index, order].T, color="0.5", linewidth=1)
        setup(axis)
        axis.set_title(depth_names[index])

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(projection="3d")
    norm = matplotlib.colors.Normalize(1, max(2, len(depth_names)))
    for index, points in enumerate(coordinates):
        axis.scatter(*points.T, color=point_colors, s=7, alpha=0.18)
        depth_color = plt.get_cmap("viridis")(norm(index + 1))
        if categorical:
            axis.scatter(*means[index].T, color=depth_color, marker="x", s=20)
        else:
            axis.plot(*means[index, order].T, color=depth_color, linewidth=1)
    setup(axis)
    depth_kind = (
        "Layer"
        if depth_names[0].startswith("Layer ")
        else "Loop"
        if "," not in depth_names[0]
        else "Captured depth"
    )
    axis.set_title(f"{label}: all {depth_kind.lower()}s")
    title(figure)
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
    figure.subplots_adjust(bottom=0.13, top=0.84)
    figure.savefig(output / f"all_{name}.png", dpi=160)
    plt.close(figure)

    columns = min(4, len(depth_names))
    rows = (len(depth_names) + columns - 1) // columns
    figure = plt.figure(figsize=(4.5 * columns, 4 * rows + 1))
    for index in range(len(depth_names)):
        axis = figure.add_subplot(rows, columns, index + 1, projection="3d")
        draw_depth(axis, index)
        axis.tick_params(labelsize=7)
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    title(figure)
    height = figure.get_figheight()
    figure.tight_layout(rect=(0, 0.8 / height, 1, 1 - 0.85 / height))
    figure.savefig(output / f"sep_{name}.png", dpi=140)
    plt.close(figure)

    # Animate one depth at a time without writing intermediate frames to disk.
    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(projection="3d")
    title(figure)
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    figure.subplots_adjust(bottom=0.13, top=0.82)

    def animate(index):
        axis.clear()
        draw_depth(axis, index)

    animation = FuncAnimation(
        figure, animate, frames=len(depth_names), interval=500, cache_frame_data=False
    )
    print(f"Saving depth animation: {len(depth_names)} frames", flush=True)
    animation.save(output / f"depth_{name}.gif", writer=PillowWriter(fps=2), dpi=100)
    plt.close(figure)

    # Sample i is the same prompt and label dictionary at every depth.
    payload = {
        "schema_version": 1,
        "manifold": name,
        "run": run,
        "color_label": label,
        "depth_names": depth_names,
        "prompts": prompts,
        "labels": sample_labels,
        "pca": {
            "basis": "shared across depths; all points centered with the fitting mean",
            "fit_mode": pca_basis,
            "fit_depth": None
            if pca_basis == "pooled"
            else depth_names[0 if pca_basis == "first" else -1],
            "fit_sample_count": len(fit_points),
            "fit_population": "individual prompt activations",
            "explained_variance_scope": "fitting population",
            "solver": "randomized",
            "random_state": 42,
            "explained_variance_ratio": variance.tolist(),
            "axes": ["PC 1", "PC 2", "PC 3"],
        },
        "points_shape": list(coordinates.shape),
        "points_order": ["depth", "prompt", "principal_component"],
        "points": coordinates.tolist(),
    }
    with (output / f"pca_{name}.json").open("w", encoding="utf-8") as file:
        json.dump(
            payload, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("ouro", "huginn", "standard"), default="ouro"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--manifold", nargs="+", choices=[*EXPERIMENTS, "all"], default=["all"]
    )
    parser.add_argument("--label", help="Override the builder's default label.")
    parser.add_argument("--loops", type=int)
    parser.add_argument("--capture", choices=("loops", "blocks"), default="loops")
    parser.add_argument(
        "--pca-basis",
        choices=("pooled", "first", "final"),
        default="final",
        help="Fit PCA on all captured depths, the first, or the final (default); project every depth with that basis.",
    )
    parser.add_argument(
        "--layers-path",
        help="Standard model's block container, if auto-detection fails.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output parent within manifolds/; model subfolder added.",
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
    root = ((args.output or HERE / "results") / args.model).resolve()
    if not root.is_relative_to(HERE):
        parser.error("All outputs must stay within the manifolds directory.")
    names = (
        list(EXPERIMENTS)
        if "all" in args.manifold
        else list(dict.fromkeys(args.manifold))
    )
    jobs = []
    for name in names:
        paths = [
            root / f"{prefix}_{name}.{extension}"
            for prefix, extension in (
                ("all", "png"),
                ("sep", "png"),
                ("depth", "gif"),
                ("pca", "json"),
            )
        ]
        if any(path.exists() for path in paths):
            parser.error(
                f"Outputs for {name} already exist in {root}; choose a fresh --output under manifolds/."
            )
        print(f"Preparing {name} prompts...", flush=True)
        prompts, labels = EXPERIMENTS[name][0]()
        label = args.label or EXPERIMENTS[name][1]
        if (
            not prompts
            or len(prompts) != len(labels)
            or any(label not in row for row in labels)
        ):
            parser.error(f"Invalid prompts or missing label {label!r} for {name}.")
        jobs.append((name, prompts, labels, label))
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args)
    if args.model == "ouro" and args.loops > model.config.total_ut_steps:
        print("Warning: Ouro was trained at fewer loops; this is an extrapolation.")
    blocks, depth_names = depth_layout(model, args)
    run = {
        "model": args.model,
        "model_dir": str((args.model_dir or HERE / "models" / args.model).resolve()),
        "loops": args.loops,
        "capture": args.capture,
        "pca_basis": args.pca_basis,
        "layers_path": args.layers_path,
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
    }
    for name, prompts, labels, label in jobs:
        print(f"\n{name}: {len(prompts)} prompts; {len(depth_names)} captured depths")
        activations = extract(model, tokenizer, prompts, args, blocks, depth_names)
        root.mkdir(parents=True, exist_ok=True)
        plot(
            activations,
            prompts,
            labels,
            label,
            depth_names,
            root,
            name,
            run,
            pca_basis=args.pca_basis,
        )
        del activations
        print(f"Saved plots, GIF, and PCA coordinates to {root}")


if __name__ == "__main__":
    main()
