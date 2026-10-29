"""Local checkpoint loading and narrowly scoped recurrent-boundary hooks.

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
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch_dtype,
        attn_implementation="eager" if model_name == "ouro" else "sdpa",
    )
    expected_type = "ouro" if model_name == "ouro" else "huginn_raven"
    if model.config.model_type != expected_type:
        raise ValueError(f"Unexpected model architecture: {model.config.model_type}")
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


def forward_model(model, model_name: str, input_ids: torch.Tensor, num_loops: int):
    """Use the upstream forward and explicit depth, with no KV caching or exits."""
    if num_loops < 1:
        raise ValueError("Loop count must be positive.")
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
