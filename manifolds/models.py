"""Local checkpoint loading and temporary residual-state capture.

Hooks observe one raw residual state per complete shared stack. They do not
reimplement either architecture or change its normalization, attention, or cache.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch


def load_model(model_name: str, model_dir: Path, device: str, dtype: str):
    """Load a local Hugging Face model directory and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_name not in {"ouro", "huginn", "standard"}:
        raise ValueError(f"Unsupported model: {model_name}")
    provenance = {"model": model_name, "local_path": str(model_dir.resolve())}
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]
    requested_device = torch.device(device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select --device cpu --dtype float32.")
    if (
        requested_device.type == "cuda"
        and torch_dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError(
            "This GPU does not support bfloat16; select float16 or float32 explicitly."
        )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, use_fast=True, trust_remote_code=False
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with character offsets is required.")
    attention_options = {}
    if model_name != "standard":
        attention_options["attn_implementation"] = (
            "eager" if model_name == "ouro" else "sdpa"
        )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch_dtype,
        **attention_options,
    )
    expected_type = {"ouro": "ouro", "huginn": "huginn_raven"}.get(model_name)
    if expected_type is not None and model.config.model_type != expected_type:
        raise ValueError(f"Unexpected model architecture: {model.config.model_type}")
    if model_name == "standard" and model.config.model_type in {"ouro", "huginn_raven"}:
        raise ValueError("Select --model ouro or --model huginn for recurrent models.")
    return model.to(requested_device).eval(), tokenizer, provenance


class LoopCapture:
    """Temporarily capture a complete shared stack's output for each loop.

    ``states`` contains [positions, hidden_size] CPU float32 tensors. ``transform``
    optionally edits the full [1, tokens, hidden_size] state before capture and
    downstream computation. Callback loop indices are **1-based**. Hook removal
    is unconditional, including on failed forwards or callback exceptions.
    """

    def __init__(
        self,
        model,
        model_name: str,
        expected_loops: int,
        positions: list[int],
        transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    ):
        if expected_loops < 1:
            raise ValueError("Expected loop count must be positive.")
        if (
            not positions
            or len(set(positions)) != len(positions)
            or any(position < 0 for position in positions)
        ):
            raise ValueError(
                "Capture positions must be nonempty, unique, and nonnegative."
            )
        if model_name == "ouro":
            self.boundary_module = model.model.layers[-1]
        elif model_name == "huginn":
            self.boundary_module = model.transformer.core_block[-1]
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        self.expected_loops = expected_loops
        self.positions = list(positions)
        self.transform = transform
        self.states: list[torch.Tensor] = []
        self._handle = None
        self._calls = 0

    def _capture(self, module, inputs, output):
        residual = output[0] if isinstance(output, tuple) else output
        if (
            not isinstance(residual, torch.Tensor)
            or residual.ndim != 3
            or residual.shape[0] != 1
        ):
            raise ValueError(
                "Expected a residual tensor with shape [1, tokens, hidden_size]."
            )
        if max(self.positions) >= residual.shape[1]:
            raise ValueError("A capture position is outside the input sequence.")
        self._calls += 1
        if self._calls > self.expected_loops:
            raise RuntimeError("Shared stack executed more loops than requested.")
        if self.transform is not None:
            changed = self.transform(residual, self._calls)
            if not isinstance(changed, torch.Tensor) or changed.shape != residual.shape:
                raise ValueError("Loop transform must preserve residual shape.")
            if changed.dtype != residual.dtype or changed.device != residual.device:
                raise ValueError(
                    "Loop transform must preserve residual dtype and device."
                )
            residual = changed
        selected = (
            residual[0, self.positions]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .clone()
        )
        self.states.append(selected)
        if self.transform is None:
            return None  # PyTorch leaves the original output untouched.
        return (residual, *output[1:]) if isinstance(output, tuple) else residual

    def __enter__(self):
        if self._handle is not None:
            raise RuntimeError("The same capture context cannot be entered twice.")
        self.states.clear()
        self._calls = 0
        self._handle = self.boundary_module.register_forward_hook(self._capture)
        return self

    def __exit__(self, error_type, error, traceback):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        if error_type is None and self._calls != self.expected_loops:
            raise RuntimeError(
                f"Expected {self.expected_loops} complete loops, observed {self._calls}."
            )
        return False


def _residual_blocks(model, model_name: str, layers_path: str | None):
    """Resolve an ordered block container without guessing individual layers."""
    if model_name == "ouro":
        candidates = ["model.layers"]
    elif model_name == "huginn":
        candidates = ["transformer.core_block"]
    elif model_name == "standard":
        candidates = [layers_path] if layers_path else ["model.layers", "transformer.h"]
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    if layers_path is not None and model_name != "standard":
        raise ValueError("--layers-path is only supported for standard transformers.")
    for path in candidates:
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue
        if not isinstance(blocks, (torch.nn.ModuleList, torch.nn.Sequential)):
            raise ValueError(f"{path} must be an ordered ModuleList or Sequential.")
        if not len(blocks):
            raise ValueError(f"No transformer blocks were found at {path}.")
        if len({id(block) for block in blocks}) != len(blocks):
            raise ValueError(f"{path} repeats a module within the block container.")
        return path, blocks
    raise ValueError(
        "Cannot locate transformer blocks. Supply --layers-path with an ordered "
        "block container, for example model.layers or transformer.h."
    )


class DepthCapture:
    """Observe residual states across recurrent loops or individual blocks.

    ``mode='loops'`` captures the last shared block in every recurrent iteration;
    ``mode='blocks'`` captures every shared block invocation. Standard transformers
    capture every layer in either mode and require ``expected_loops=1``.

    ``states`` contains detached [positions, hidden_size] CPU float32 tensors.
    Corresponding ``depth_points`` dictionaries use one-based depth, loop, and
    block indices. ``executed_blocks`` counts completed transformer blocks,
    including Huginn's prelude. Huginn's captured states cover only its recurrent
    core, before the final outer normalization and coda. Ouro's loop endpoints
    precede its outer normalization, matching ``LoopCapture``.

    All hooks return None, leaving outputs unchanged. A context covers exactly
    one model forward; hook order and execution counts are checked explicitly.
    """

    def __init__(
        self,
        model,
        model_name: str,
        expected_loops: int,
        positions: list[int],
        mode: str = "loops",
        layers_path: str | None = None,
    ):
        if expected_loops < 1:
            raise ValueError("Expected loop count must be positive.")
        if model_name == "standard" and expected_loops != 1:
            raise ValueError("Standard transformers require exactly one forward pass.")
        if mode not in {"loops", "blocks"}:
            raise ValueError("Capture mode must be loops or blocks.")
        if (
            not positions
            or len(set(positions)) != len(positions)
            or any(position < 0 for position in positions)
        ):
            raise ValueError("Capture positions must be nonempty, unique, and nonnegative.")
        self.layers_path, self._blocks = _residual_blocks(model, model_name, layers_path)
        self._prelude = list(model.transformer.prelude) if model_name == "huginn" else []
        self.model_name = model_name
        self.expected_loops = expected_loops
        self.positions = list(positions)
        self.mode = mode
        self.blocks_per_loop = len(self._blocks)
        self.prelude_blocks = len(self._prelude)
        self.states: list[torch.Tensor] = []
        self.depth_points: list[dict] = []
        for loop in range(1, expected_loops + 1):
            for block in range(1, self.blocks_per_loop + 1):
                if self._captures_block(block - 1):
                    self.depth_points.append(
                        {
                            "index": len(self.depth_points) + 1,
                            "loop": loop,
                            "block": block,
                            "executed_blocks": (
                                self.prelude_blocks
                                + (loop - 1) * self.blocks_per_loop
                                + block
                            ),
                            "module_path": f"{self.layers_path}.{block - 1}",
                            "stage": "standard" if model_name == "standard" else "core",
                        }
                    )
        self._handles = []
        self._core_calls = 0
        self._prelude_calls = 0

    def _captures_block(self, block_index: int) -> bool:
        return (
            self.model_name == "standard"
            or self.mode == "blocks"
            or block_index == self.blocks_per_loop - 1
        )

    def _observe_prelude(self, block_index: int):
        def hook(module, inputs, output):
            if self._core_calls or block_index != self._prelude_calls:
                raise RuntimeError("Huginn prelude blocks executed in an unexpected order.")
            self._prelude_calls += 1

        return hook

    def _observe_block(self, block_index: int):
        def hook(module, inputs, output):
            if self._prelude_calls != self.prelude_blocks:
                raise RuntimeError("The recurrent core ran before the expected prelude.")
            expected_calls = self.expected_loops * self.blocks_per_loop
            if self._core_calls >= expected_calls:
                raise RuntimeError("Transformer blocks executed more times than requested.")
            if block_index != self._core_calls % self.blocks_per_loop:
                raise RuntimeError("Transformer blocks executed in an unexpected order.")
            self._core_calls += 1
            if not self._captures_block(block_index):
                return None
            residual = output[0] if isinstance(output, tuple) else output
            if (
                not isinstance(residual, torch.Tensor)
                or residual.ndim != 3
                or residual.shape[0] != 1
            ):
                raise ValueError(
                    "Expected a residual tensor with shape [1, tokens, hidden_size]."
                )
            if max(self.positions) >= residual.shape[1]:
                raise ValueError("A capture position is outside the input sequence.")
            self.states.append(
                residual[0, self.positions]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .clone()
            )
            return None

        return hook

    def _remove_hooks(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self):
        if self._handles:
            raise RuntimeError("The same capture context cannot be entered twice.")
        self.states.clear()
        self._core_calls = 0
        self._prelude_calls = 0
        try:
            for block_index, block in enumerate(self._prelude):
                self._handles.append(
                    block.register_forward_hook(self._observe_prelude(block_index))
                )
            for block_index, block in enumerate(self._blocks):
                self._handles.append(
                    block.register_forward_hook(self._observe_block(block_index))
                )
        except BaseException:
            self._remove_hooks()
            raise
        return self

    def __exit__(self, error_type, error, traceback):
        self._remove_hooks()
        expected_calls = self.expected_loops * self.blocks_per_loop
        if error_type is None and (
            self._core_calls != expected_calls
            or self._prelude_calls != self.prelude_blocks
            or len(self.states) != len(self.depth_points)
        ):
            raise RuntimeError(
                f"Expected {expected_calls} transformer block calls and "
                f"{len(self.depth_points)} captured states; observed "
                f"{self._core_calls} calls and {len(self.states)} states."
            )
        return False


def forward_model(model, model_name: str, input_ids: torch.Tensor, num_loops: int):
    """Use the upstream forward and explicit depth, with no KV caching or exits."""
    if num_loops < 1:
        raise ValueError("Loop count must be positive.")
    if model_name == "standard":
        if num_loops != 1:
            raise ValueError("Standard transformers require exactly one forward pass.")
        return model(input_ids=input_ids, use_cache=False)
    if model_name == "ouro":
        original_steps = model.model.total_ut_steps
        try:
            model.model.total_ut_steps = num_loops
            return model(
                input_ids=input_ids,
                use_cache=False,
                exit_at_step=num_loops - 1,
                use_weighted_exit=False,
            )
        finally:
            model.model.total_ut_steps = original_steps
    if model_name == "huginn":
        return model(
            input_ids=input_ids,
            num_steps=num_loops,
            use_cache=False,
            output_details={
                "return_logits": True,
                "return_latents": False,
                "return_head": False,
                "return_stats": False,
            },
        )
    raise ValueError(f"Unsupported model: {model_name}")
