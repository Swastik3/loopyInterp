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


def build_hop_task(task, hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    """Matched random lookup problems with exactly balanced single-digit answers."""
    hops = sorted(set(hops))
    if not hops or min(hops) < 0 or max(hops) > 9:
        raise ValueError("Hop counts must be between 0 and 9.")
    if samples_per_hop < 20 or samples_per_hop % 20:
        raise ValueError("Samples per hop must be a positive multiple of 20.")
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    relations = ["next"] if task == "pointer_chase" else ["red", "blue"]
    for graph_id in range(samples_per_hop // 20):
        tables = {}
        facts = []
        for relation in relations:
            # A 20-cycle avoids a shorter backward route for up to 9 repeats.
            cycle = rng.permutation(20).tolist()
            tables[relation] = {
                node: cycle[(index + 1) % 20] for index, node in enumerate(cycle)
            }
            facts.extend(
                f"{relation}({node}) = {tables[relation][node]}" for node in range(20)
            )
        rng.shuffle(facts)
        operations = rng.choice(relations, size=max(hops)).tolist()
        context = "\n".join(facts)
        if task == "relation_chain":
            context += "\nOperations, left to right: " + (
                ", ".join(operations) or "none"
            )
        for start in range(20):
            full_path = [start]
            for operation in operations:
                full_path.append(tables[operation][full_path[-1]])
            for count in hops:
                question = (
                    f"Start at {start}. Follow next exactly {count} times."
                    if task == "pointer_chase"
                    else f"Start at {start}. Apply only the first {count} operations, left to right."
                )
                prompts.append(
                    "Use the lookup rules below on states 0-19. Return only the last "
                    "digit of the final state (0-9), with no spaces or explanation.\n"
                    + context
                    + "\n"
                    + question
                    + "\nAnswer:"
                )
                labels.append(
                    {
                        "answer": full_path[count] % 10,
                        "final_state": full_path[count],
                        "start": start,
                        "hops": count,
                        "graph_id": graph_id,
                        "instance": graph_id * 20 + start,
                        "path": full_path[: count + 1],
                        "operations": operations[:count],
                    }
                )
    return prompts, labels


def build_pointer_chase(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    return build_hop_task("pointer_chase", hops, samples_per_hop, seed)


def build_relation_chain(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    return build_hop_task("relation_chain", hops, samples_per_hop, seed)


REASONING_TASKS = {"pointer_chase", "relation_chain"}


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
    "pointer_chase": (build_pointer_chase, "answer"),
    "relation_chain": (build_relation_chain, "answer"),
}


def single_token_answers(tokenizer, prompts, labels):
    """Check actual prompt boundaries, not just standalone digit tokenization."""
    encoded = [
        tokenizer.encode(str(digit), add_special_tokens=False) for digit in range(10)
    ]
    if any(len(tokens) != 1 for tokens in encoded):
        raise ValueError(
            "This tokenizer does not encode each answer digit as one token."
        )
    answer_ids = [tokens[0] for tokens in encoded]
    if len(set(answer_ids)) != 10:
        raise ValueError("Answer digits must have distinct token IDs.")
    for index, (prompt, row) in enumerate(zip(prompts, labels)):
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        completion = tokenizer.encode(
            prompt + str(row["answer"]), add_special_tokens=False
        )
        if completion != prefix + [answer_ids[row["answer"]]]:
            raise ValueError(
                f"Example {index} does not have a one-token answer at its prompt boundary."
            )
    return answer_ids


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


def native_loop_logits(model, name, residual):
    """Halt after a complete loop and apply the architecture's trained readout."""
    if name == "ouro":
        # No attention follows the norm, so only the last token is needed.
        return model.lm_head(model.model.norm(residual[:, -1:, :]))[0, -1].float()
    if name != "huginn":
        raise ValueError("Native loop readout is supported for Ouro and Huginn only.")

    # Use Huginn's own normalize -> coda -> normalize -> head implementation.
    # Coda attention needs the full sequence. Slice only when it reaches lm_head.
    def last_token(module, inputs):
        return (inputs[0][:, -1:, :], *inputs[1:])

    handle = model.lm_head.register_forward_pre_hook(last_token)
    try:
        return model.predict_from_latents(residual).logits[0, -1].float()
    finally:
        handle.remove()


def loop_distribution_summary(log_probs, answer_ids):
    """Compare full-vocabulary distributions in RAM; return only small arrays."""
    log_probs = torch.stack(log_probs)
    final = log_probs[-1]
    final_token = int(final.argmax().item())
    probabilities = log_probs.exp()
    kl = (
        (probabilities * (log_probs - final))
        .sum(dim=-1, dtype=torch.float64)
        .clamp_min(0)
    )
    return {
        "final_token_id": final_token,
        "final_token_probability": probabilities[:, final_token].tolist(),
        "kl_to_final": kl.tolist(),
        "top_token_ids": log_probs.argmax(dim=-1).tolist(),
        "answer_probabilities": probabilities[:, answer_ids].tolist()
        if answer_ids is not None
        else None,
    }


def capture_prompt(model, ids, args, blocks, depth_names, answer_ids=None):
    """Observe last-token residuals; always remove hooks, including on failure."""
    states, handles = [], []
    prediction = None
    readout = getattr(args, "loop_readout", True) and args.model in {"ouro", "huginn"}
    loop_log_probs = []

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
        # With block capture enabled, read out only the last block of each loop.
        # The last loop uses the actual final output below, avoiding a second coda.
        if readout and module is blocks[-1] and len(loop_log_probs) < args.loops - 1:
            device_ids = [residual.device.index] if residual.is_cuda else []
            with torch.inference_mode(), torch.random.fork_rng(devices=device_ids):
                logits = native_loop_logits(model, args.model, residual)
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite loop-readout logits.")
                loop_log_probs.append(logits.log_softmax(dim=-1).cpu())

    try:
        for block in blocks:
            handles.append(block.register_forward_hook(observe))
        with torch.inference_mode():
            output = forward(model, args.model, ids, args.loops)
            if answer_ids is not None or readout:
                logits = output.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite final-answer logits.")
                prediction = {}
                if answer_ids is not None:
                    prediction.update(
                        {
                            "token_id": int(logits.argmax().item()),
                            "digit_choice": int(logits[answer_ids].argmax().item()),
                            "digit_probabilities": logits.softmax(dim=-1)[answer_ids]
                            .cpu()
                            .tolist(),
                        }
                    )
                if readout:
                    loop_log_probs.append(logits.log_softmax(dim=-1).cpu())
                    if len(loop_log_probs) != args.loops:
                        raise RuntimeError(
                            "Expected one native readout per completed loop."
                        )
                    prediction["loop_readout"] = loop_distribution_summary(
                        loop_log_probs, answer_ids
                    )
            del output
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(depth_names):
        raise RuntimeError(
            f"Expected {len(depth_names)} captured depths, got {len(states)}."
        )
    return torch.stack(states).numpy(), prediction


def extract(
    model,
    tokenizer,
    prompts,
    args,
    blocks,
    depth_names,
    answer_ids=None,
    instance_ids=None,
):
    context = getattr(model.config, "block_size", None) or getattr(
        model.config, "max_position_embeddings", args.max_tokens
    )
    activations = None
    predictions = []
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
        # Pair Huginn's random initialization across hop conditions of one instance.
        torch.manual_seed(
            args.seed + (instance_ids[index] if instance_ids is not None else index)
        )
        states, prediction = capture_prompt(
            model, ids, args, blocks, depth_names, answer_ids
        )
        if prediction is not None:
            predictions.append(prediction)
        if not np.isfinite(states).all():
            raise ValueError(f"Non-finite activation at prompt {index}.")
        if activations is None:
            activations = np.empty(
                (len(depth_names), len(prompts), states.shape[-1]), dtype=np.float32
            )
        activations[:, index] = states
    return activations, predictions


def evaluate_answers(predictions, labels, answer_ids, tokenizer):
    """Score the actual next token and, separately, the best digit-only choice."""
    if len(predictions) != len(labels):
        raise ValueError("Predictions must align with every labeled prompt.")
    records = []
    for prediction, row in zip(predictions, labels):
        target = row["answer"]
        records.append(
            {
                "hops": row["hops"],
                "target": target,
                "target_token_id": answer_ids[target],
                "predicted_token_id": prediction["token_id"],
                "predicted_text": tokenizer.decode([prediction["token_id"]]),
                "digit_choice": prediction["digit_choice"],
                "correct": prediction["token_id"] == answer_ids[target],
                "digit_choice_correct": prediction["digit_choice"] == target,
                "target_probability": prediction["digit_probabilities"][target],
            }
        )
    by_hops = []
    for hops in sorted({row["hops"] for row in records}):
        group = [row for row in records if row["hops"] == hops]
        summary = {
            "hops": hops,
            "count": len(group),
            "accuracy": float(np.mean([row["correct"] for row in group])),
            "digit_choice_accuracy": float(
                np.mean([row["digit_choice_correct"] for row in group])
            ),
            "mean_target_probability": float(
                np.mean([row["target_probability"] for row in group])
            ),
        }
        by_hops.append(summary)
        print(
            f"{hops} hops: next-token accuracy {summary['accuracy']:.1%}; digit-only {summary['digit_choice_accuracy']:.1%}"
        )
    return {
        "answer_tokens": {
            str(digit): token_id for digit, token_id in enumerate(answer_ids)
        },
        "scoring": "Final output logits from the same forward pass; no generated reasoning tokens. Digit-only accuracy restricts the choice to 0-9.",
        "digit_choice_chance": 0.1,
        "by_hops": by_hops,
        "predictions": records,
    }


def summarize_loop_readouts(predictions, labels, answer_ids, tokenizer, model_name):
    """Aggregate per-example readouts, grouping reasoning tasks by required hops."""
    if not predictions or "loop_readout" not in predictions[0]:
        return None
    examples = []
    for prediction, row in zip(predictions, labels):
        readout = prediction["loop_readout"]
        record = {
            key: value
            for key, value in readout.items()
            if key != "answer_probabilities"
        }
        record["final_token_text"] = tokenizer.decode([record["final_token_id"]])
        record["top_token_texts"] = [
            tokenizer.decode([token]) for token in record["top_token_ids"]
        ]
        record["hops"] = row.get("hops")
        if answer_ids is not None:
            record["target_token_id"] = answer_ids[row["answer"]]
            record["target_probability"] = [
                values[row["answer"]] for values in readout["answer_probabilities"]
            ]
        examples.append(record)
    groups = sorted({row["hops"] for row in examples})
    summaries = []
    for hops in groups:
        group = [row for row in examples if row["hops"] == hops]
        summary = {"hops": hops, "count": len(group)}
        for field in ("final_token_probability", "kl_to_final", "target_probability"):
            if field in group[0]:
                summary[f"mean_{field}"] = np.mean(
                    [row[field] for row in group], axis=0
                ).tolist()
        summaries.append(summary)
    return {
        "method": "RMSNorm then lm_head"
        if model_name == "ouro"
        else "predict_from_latents: norm, full-sequence coda, norm, lm_head",
        "loops": list(range(1, len(examples[0]["kl_to_final"]) + 1)),
        "probability_scope": "full vocabulary, not restricted to digits",
        "kl_direction": "D_KL(p_loop || p_final)",
        "kl_units": "nats",
        "aggregation": "compute KL per prompt before averaging; final-token curves follow each prompt's final argmax token",
        "by_hops": summaries,
        "examples": examples,
    }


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
    evaluation=None,
    loop_readout=None,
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
    if evaluation is not None:
        payload["evaluation"] = evaluation
    if loop_readout is not None:
        payload["loop_readout"] = loop_readout
    with (output / f"pca_{name}.json").open("w", encoding="utf-8") as file:
        json.dump(
            payload, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")
    if evaluation is not None:
        summaries = evaluation["by_hops"]
        hops = [row["hops"] for row in summaries]
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(
            hops,
            [row["accuracy"] for row in summaries],
            "o-",
            label="Unrestricted next token",
        )
        axis.plot(
            hops,
            [row["digit_choice_accuracy"] for row in summaries],
            "o--",
            label="Digit-only choice",
        )
        axis.axhline(0.1, color="0.5", linestyle=":", label="Uniform random digit")
        axis.set(
            xlabel="Required hops",
            ylabel="Accuracy",
            ylim=(0, 1.05),
            xticks=hops,
            title=run_title,
        )
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output / f"accuracy_{name}.png", dpi=160)
        plt.close(figure)
    if loop_readout is not None:
        panels = [
            ("mean_final_token_probability", "P(final-loop predicted token)"),
            ("mean_kl_to_final", "KL(loop || final), nats"),
        ]
        if "mean_target_probability" in loop_readout["by_hops"][0]:
            panels.insert(0, ("mean_target_probability", "P(correct target token)"))
        figure, axes = plt.subplots(
            1, len(panels), figsize=(5 * len(panels), 4), squeeze=False
        )
        for axis, (field, title) in zip(axes[0], panels):
            for group in loop_readout["by_hops"]:
                label = (
                    "All prompts" if group["hops"] is None else f"{group['hops']} hops"
                )
                axis.plot(loop_readout["loops"], group[field], ".-", label=label)
            axis.set(xlabel="Completed loops", ylabel=title, title=title)
            if "probability" in field:
                maximum = max(max(group[field]) for group in loop_readout["by_hops"])
                axis.set_ylim(0, min(1, max(maximum * 1.1, 1e-12)))
                axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
            axis.xaxis.set_major_locator(
                matplotlib.ticker.MaxNLocator(nbins=8, integer=True)
            )
            axis.legend(fontsize=8)
        figure.suptitle(run_title + " | native readout", fontsize=11)
        figure.tight_layout()
        figure.savefig(output / f"readout_{name}.png", dpi=160)
        plt.close(figure)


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
    parser.add_argument(
        "--hops",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8],
        help="Required hops for reasoning tasks; 0-9. Zero is a direct-answer control.",
    )
    parser.add_argument(
        "--samples-per-hop",
        type=int,
        default=100,
        help="Reasoning examples per hop count; positive multiple of 20.",
    )
    parser.add_argument("--capture", choices=("loops", "blocks"), default="loops")
    parser.add_argument(
        "--loop-readout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use each looped model's native final readout at every loop (default). Disable with --no-loop-readout.",
    )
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
    if not args.hops or min(args.hops) < 0 or max(args.hops) > 9:
        parser.error("Hop counts must be between 0 and 9.")
    if args.samples_per_hop < 20 or args.samples_per_hop % 20:
        parser.error("--samples-per-hop must be a positive multiple of 20.")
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
        if name in REASONING_TASKS:
            paths.append(root / f"accuracy_{name}.png")
        if args.loop_readout and args.model in {"ouro", "huginn"}:
            paths.append(root / f"readout_{name}.png")
        if any(path.exists() for path in paths):
            parser.error(
                f"Outputs for {name} already exist in {root}; choose a fresh --output under manifolds/."
            )
        print(f"Preparing {name} prompts...", flush=True)
        builder = EXPERIMENTS[name][0]
        prompts, labels = (
            builder(args.hops, args.samples_per_hop, args.seed)
            if name in REASONING_TASKS
            else builder()
        )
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
        "loop_readout": args.loop_readout and args.model in {"ouro", "huginn"},
        "layers_path": args.layers_path,
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
    }
    if any(name in REASONING_TASKS for name in names):
        run["reasoning"] = {
            "hops": sorted(set(args.hops)),
            "samples_per_hop": args.samples_per_hop,
            "seed": args.seed,
            "state_count": 20,
            "answer_rule": "final_state % 10",
            "model_seed_rule": "seed + instance",
        }
    for name, prompts, labels, label in jobs:
        print(f"\n{name}: {len(prompts)} prompts; {len(depth_names)} captured depths")
        answer_ids = (
            single_token_answers(tokenizer, prompts, labels)
            if name in REASONING_TASKS
            else None
        )
        activations, predictions = extract(
            model,
            tokenizer,
            prompts,
            args,
            blocks,
            depth_names,
            answer_ids,
            instance_ids=[row["instance"] for row in labels]
            if answer_ids is not None
            else None,
        )
        evaluation = (
            evaluate_answers(predictions, labels, answer_ids, tokenizer)
            if answer_ids is not None
            else None
        )
        readout = summarize_loop_readouts(
            predictions, labels, answer_ids, tokenizer, args.model
        )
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
            evaluation=evaluation,
            loop_readout=readout,
        )
        del activations
        print(f"Saved plots, GIF, and PCA coordinates to {root}")


if __name__ == "__main__":
    main()
