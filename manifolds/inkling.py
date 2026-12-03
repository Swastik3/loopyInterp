"""Text-only Inkling geometry capture, using its native backbone.

Inkling's decoder returns a partial block sum from its attention-residual
architecture, rather than a conventional cumulative residual stream. Prelude
blocks count toward matched depth; coda blocks do not. Raw states stay in RAM.
The coda needs multiple block states, so intermediate readouts are not inferred
from a captured tensor.
"""

import numpy as np
import torch
from tqdm.auto import tqdm


def capture(backbone, ids, selected, passes):
    """Capture requested zero-based prelude/core visits in execution order."""
    config = backbone.config
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    layers = list(backbone.layers)
    order = list(range(start)) + list(range(start, end)) * passes
    selected = set(selected)
    if not selected or not selected.issubset(range(len(order))):
        raise ValueError("Capture indices must select available prelude/core blocks.")
    observed, states, handles = [], [], []

    def observe(index, output):
        position = len(observed)
        if position >= len(order) or index != order[position]:
            raise RuntimeError("Unexpected Inkling prelude/core execution order.")
        observed.append(index)
        if position in selected:
            if not isinstance(output, torch.Tensor) or output.ndim != 3:
                raise ValueError("Expected Inkling partial block sum [1, tokens, hidden].")
            states.append(output[0, -1].detach().float().cpu().numpy().copy())

    try:
        for index in range(end):
            handles.append(
                layers[index].register_forward_hook(
                    lambda module, inputs, output, index=index: observe(index, output)
                )
            )
        with torch.inference_mode():
            backbone(input_ids=ids, use_cache=False)
        if len(observed) != len(order):
            raise RuntimeError("Inkling did not execute the requested number of loops.")
        return np.stack(states)
    finally:
        for handle in handles:
            handle.remove()


def prepare_jobs(args, experiment, parser, tokenizer, root):
    """Validate prompts and features before allocating checkpoint weights."""
    names = (
        list(experiment.EXPERIMENTS)
        if "all" in args.manifold
        else list(dict.fromkeys(args.manifold))
    )
    jobs = []
    for name in names:
        default_label = experiment.EXPERIMENTS[name][1]
        try:
            experiment.task_output_directory(root, name)
            source, labels = experiment.build_task(name, args)
            label = args.label or default_label
            features = list(dict.fromkeys(
                [label, *(args.plot_features or experiment.PLOT_FEATURES.get(name, []))]
            ))
            if not source or len(source) != len(labels):
                raise ValueError("Expected one label dictionary per prompt.")
            for feature in features:
                if not all(
                    feature in row
                    and isinstance(row[feature], (str, int, float, bool, np.number))
                    for row in labels
                ):
                    raise ValueError(f"{feature!r} must be a saved scalar label.")
            prompts = experiment.format_prompts(
                name, source, tokenizer, chat_template=args.chat_template
            )
            if args.with_answer:
                prompts = experiment.append_gold_answers(
                    name, prompts, labels, chat_template=args.chat_template
                )
            encoded = []
            for index, prompt in enumerate(prompts):
                ids = tokenizer(
                    prompt, return_tensors="pt", add_special_tokens=False
                )["input_ids"]
                if not 1 <= ids.shape[1] <= args.max_tokens:
                    raise ValueError(
                        f"Prompt {index} exceeds --max-tokens; no truncation performed."
                    )
                encoded.append(ids)
        except ValueError as error:
            parser.error(f"{name}: {error}")
        jobs.append((name, source, prompts, encoded, labels, label, features))
    return jobs


def load_options(args, parser):
    """Use Accelerate module offloading for the dequantized HF checkpoint."""
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type not in {"cpu", "cuda"}:
        parser.error("Inkling supports --device cpu or cuda[:index].")
    options = {
        "dtype": getattr(torch, args.dtype),
        "attn_implementation": "eager",
        "local_files_only": True,
    }
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; use --device cpu explicitly.")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if not 0 <= index < torch.cuda.device_count():
            parser.error(f"CUDA device {index} is not visible.")
        options.update(
            device_map="auto",
            max_memory={index: args.inkling_gpu_memory, "cpu": args.inkling_cpu_memory},
        )
    elif args.device_map:
        parser.error("Inkling --device-map auto requires CUDA.")
    return device, options


def collect(args, experiment, parser):
    """Run the released checkpoint at its trained three-pass budget."""
    if args.loops not in (None, 3):
        parser.error("The released Inkling Mini checkpoint requires --loops 3.")
    if args.layers_path:
        parser.error("--layers-path is for standard models; Inkling has a fixed layout.")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive.")
    if args.match_blocks is not None and (
        args.match_blocks < 8 or args.match_blocks % 4
    ):
        parser.error("--match-blocks must be a multiple of four and at least eight.")
    args.loops = 3
    args.loop_readout = False
    args.dtype = args.dtype or (
        "bfloat16" if args.device.startswith("cuda") else "float32"
    )
    device, options = load_options(args, parser)
    default_output = experiment.HERE / (
        "results_with_answer" if args.with_answer else "results"
    )
    root = ((args.output or default_output) / "inkling").resolve()
    if not root.is_relative_to(experiment.HERE):
        parser.error("All outputs must stay within manifolds/.")
    directory = (
        args.model_dir or experiment.HERE.parent / "models" / "inkling-2-mini"
    ).resolve()
    if not (directory / "config.json").is_file():
        parser.error(f"Missing Inkling checkpoint: {directory}")
    try:
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            Inkling2LoopForConditionalGeneration,
        )
    except ImportError as error:
        raise RuntimeError(
            "Inkling requires its separate Transformers environment; "
            "see manifolds/requirements-inkling.txt and README.md."
        ) from error

    # Config-only preflight: reject an incompatible layout or depth before loading.
    model_config = AutoConfig.from_pretrained(directory, local_files_only=True)
    if model_config.model_type != "inkling2_loop":
        parser.error("Expected the Inkling-2-Mini multimodal checkpoint.")
    config = model_config.text_config
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    width = end - start
    if not 0 <= start < end <= config.num_hidden_layers or config.loop_num_passes != 3:
        parser.error("Unsupported Inkling loop layout.")
    available = start + 3 * width
    if args.match_blocks is not None and args.match_blocks > available:
        parser.error(
            f"Inkling has {available} executed blocks through its recurrent endpoint; "
            f"cannot reach --match-blocks {args.match_blocks}."
        )
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    jobs = prepare_jobs(args, experiment, parser, tokenizer, root)
    print(
        "Inkling geometry only: no accuracy or intermediate readouts. "
        "HF loading dequantizes weights; CPU offloading is not an expert cache.",
        flush=True,
    )
    if device.type == "cuda":
        options["offload_folder"] = str(directory / "offload")
    torch.manual_seed(args.seed)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        directory, **options
    ).eval()
    if device.type == "cpu":
        model.to(device)
    backbone = model.model.language_model

    native = (
        list(range(start + width - 1, available, width))
        if args.capture == "loops" else list(range(start, available))
    )
    matched = list(range(3, args.match_blocks or 0, 4))
    core = list(range(start, available))
    selected = sorted(set(
        native + matched + (core if args.within_loop_evolution else [])
    ))
    positions = {depth: index for index, depth in enumerate(selected)}
    depth_names = (
        [f"Loop {loop}, block {block}" for loop in range(1, 4)
         for block in range(1, width + 1)]
        if args.capture == "blocks" else [f"Loop {loop}" for loop in range(1, 4)]
    )
    run = {
        "model": "inkling",
        "model_dir": str(directory),
        "architecture": {
            "model_type": model_config.model_type,
            "num_hidden_layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
        },
        "loops": 3,
        "within_loop_evolution": args.within_loop_evolution,
        "blocks_per_loop": width,
        "prelude_blocks": start,
        "capture": args.capture,
        "chat_template": args.chat_template,
        "with_answer": args.with_answer,
        "prompt_format": "chat_template" if args.chat_template else "raw",
        "pca_basis": args.pca_basis,
        "loop_readout": False,
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "weekday_max_offset": args.weekday_max_offset,
        "capture_state": "decoder partial block sum; attention residual architecture",
        "placement": {
            key: str(value) for key, value in getattr(model, "hf_device_map", {}).items()
        },
    }
    if args.match_blocks is not None:
        run["match_blocks"] = args.match_blocks
    for name, source, prompts, encoded, labels, label, features in jobs:
        captured = None
        for index, ids in enumerate(tqdm(encoded, desc=f"Inkling {name}", unit="prompt")):
            # An offloaded embedding's weight can be on meta. Keep IDs on CPU;
            # Accelerate's module hooks move them to the embedding execution device.
            torch.manual_seed(args.seed + labels[index]["instance"])
            states = capture(backbone, ids, selected, 3)
            if captured is None:
                captured = np.empty(
                    (len(selected), len(prompts), states.shape[-1]), dtype=np.float32
                )
            captured[:, index] = states
        states = experiment.select_depths(captured, [positions[i] for i in native])
        matched_states = (
            experiment.select_depths(captured, [positions[i] for i in matched])
            if matched else None
        )
        within = (
            experiment.select_depths(captured, [positions[i] for i in core])
            if args.within_loop_evolution else None
        )
        evolution = args.evolution or args.match_blocks is not None or args.within_loop_evolution
        stride = width if args.capture == "blocks" else 1
        experiment.plot(
            states, prompts, labels, label, depth_names,
            experiment.reset_task_directory(root, name), name, run,
            pca_basis=args.pca_basis, plot_features=features,
            evolution_depths=slice(stride - 1, None, stride) if evolution else None,
            matched_states=matched_states, within_loop_states=within,
            source_prompts=source,
        )
        del captured, states, matched_states, within
