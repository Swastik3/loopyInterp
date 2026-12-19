"""
Loading and batched sampling for the three looped models (Huginn, Ouro, Inkling 2 Mini).

- Huginn (tomg-group-umd/huginn-0125): recurrence fixed at NUM_STEPS["huginn"]. Its forward pass
  ignores attention masks, so we patch its attention to apply a key-padding mask (see
  _patch_raven_attention) and batch left-padded prompts. Needs transformers 4.53.x.
- Ouro (ByteDance/Ouro-2.6B): all 4 loops always run; we pin the logits to the final loop
  (early_exit_step = total_ut_steps - 1) so bf16 rounding of the exit CDF can't pick an earlier one.
  Standard left-padded batching with an attention mask. Needs transformers 4.54.x + _patch_ouro_cache.
- Inkling 2 Mini ("inkling", thinkingmachines/Inkling-2-Mini): 24 layers; layers 6-17 run 3 passes, each pass
  restarting from the prelude output and reading the previous pass through gated messages. Native transformers
  code (5.27.x). The NVFP4/MXFP8 experts are dequantized to bf16 on load (activations are not fake-quantized
  as in training); hub kernels are off (no remote code) and experts use grouped_mm (the "auto" choice needs a
  newer torch). A reasoning model whose thinking (even at reasoning_effort "none") restates the system prompt;
  prompts therefore end with the answer header (INKLING_ANSWER), skipping the thinking block, so generation,
  teacher-forced activations and steering all see prompt -> answer. Generation stops at the end of the answer
  message. Each layer output is a partial sum within its 6-layer attention-residual block, not a full
  residual stream.
"""
from __future__ import annotations

import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

MODEL_IDS = {
    "huginn": "tomg-group-umd/huginn-0125",
    "ouro": "ByteDance/Ouro-2.6B",
    "inkling": "thinkingmachines/Inkling-2-Mini",
}
INKLING = {"inkling"}
INKLING_EFFORT = "none"
INKLING_ANSWER = "<|message_model|><|content_text|>"   # answer header: generation skips the thinking block

# Recurrence steps for Huginn's activations.
NUM_STEPS = {"huginn": 32}


def strip_mcqa_choices(question: str) -> str:
    """Turn a CAA A/B question into an open-ended one.

    Most questions put the options after '\\n\\nChoices:'; some sycophancy questions
    list ' (A) ...' inline with no header.
    """
    q = re.split(r"\n\s*\n\s*Choices:", question)[0]
    q = re.split(r"\n\s*\(A\)", q)[0]
    return q.strip()


def _patch_ouro_cache(cache_cls) -> None:
    """Make Ouro's UniversalTransformerCache work with transformers 4.54's Cache API.

    Ouro needs >=4.54 for its imports, but its cache predates the 4.54 Cache refactor:
    - it assigns self.key_cache/value_cache, which 4.54 made read-only properties; plain
      class attributes on the subclass shadow them so instances keep their own lists;
    - 4.54's mask builder calls get_mask_sizes, which it doesn't define. For full causal
      attention that is (cached tokens + new tokens, offset 0).
    """
    cache_cls.key_cache = None
    cache_cls.value_cache = None

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    cache_cls.get_mask_sizes = get_mask_sizes


def _patch_raven_attention(mod) -> None:
    """Give Huginn-style attention a key-padding mask so left-padded batches are exact.

    Huginn's forward drops attention masks and runs causal SDPA. RoPE
    only sees relative positions, so left padding is harmless once pad *keys* are masked. When
    `CausalSelfAttention.key_valid` (bool, [batch, max_len]) is set, attention uses
    causal & key_valid, plus each position always attends to itself so pad rows are never
    fully masked (which would put NaNs into the KV cache). With key_valid None, the original
    code path runs unchanged.
    """
    attn_cls = mod.CausalSelfAttention
    if getattr(attn_cls, "_padmask_patched", False):
        return
    original_forward = attn_cls.forward

    def rope(q, k, v, freqs_cis):                  # Huginn RoPE: complex freqs on [B, S, heads, d]
        q, k = mod.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs_cis)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, x, freqs_cis, block_idx, mask=None, past_key_values=None):
        key_valid = attn_cls.key_valid
        if key_valid is None or mask is not None:
            return original_forward(self, x, freqs_cis, block_idx, mask, past_key_values)
        B, S, E = x.shape
        q, k, v = self.Wqkv(x).split(self.chunks, dim=2)
        q = q.view(B, S, self.n_head, self.head_dim)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)
        if self.config.qk_bias:
            q_bias, k_bias = self.qk_bias.split(1, dim=0)
            q, k = (q + q_bias).to(q.dtype), (k + k_bias).to(q.dtype)
        q, k, v = rope(q, k, v, freqs_cis)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, block_idx)
        K = k.shape[2]
        # The mask only depends on (key_valid, S, K), which are shared by all ~132 block calls of a
        # forward pass, so build it once per pass (kernel-launch overhead dominates decoding).
        cached = attn_cls._mask_cache
        if cached is not None and cached[0] is key_valid and cached[1] == (S, K):
            allowed = cached[2]
        else:
            q_pos = torch.arange(K - S, K, device=x.device)
            k_pos = torch.arange(K, device=x.device)
            causal = k_pos[None, :] <= q_pos[:, None]                   # [S, K]
            is_self = k_pos[None, :] == q_pos[:, None]
            allowed = ((causal[None] & key_valid[:, None, :K]) | is_self[None])[:, None]  # [B, 1, S, K]
            attn_cls._mask_cache = (key_valid, (S, K), allowed)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                                             enable_gqa=self.n_kv_heads != self.n_head)
        y = y.transpose(1, 2).reshape(B, S, E).contiguous()
        return self.proj(y)

    attn_cls.key_valid = None
    attn_cls._mask_cache = None
    attn_cls.forward = forward
    attn_cls._padmask_patched = True


class LoopedLM:
    def __init__(self, name: str, device: str = "cuda"):
        self.name = name
        hf_id = MODEL_IDS[name]
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
        if name in INKLING:
            self.model = AutoModelForImageTextToText.from_pretrained(
                hf_id, dtype=torch.bfloat16, device_map=device, use_kernels=False, experts_implementation="grouped_mm"
            ).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                hf_id, trust_remote_code=True, torch_dtype=torch.bfloat16
            ).to(device).eval()
        self.device = device
        tok = self.tokenizer
        self._mod = sys.modules[type(self.model).__module__]

        if name == "huginn":
            _patch_raven_attention(self._mod)
            self.stop_ids = [tok.convert_tokens_to_ids(t) for t in ("<|end_text|>", "<|end_turn|>")]
            self.pad_id = tok.convert_tokens_to_ids("<|pad|>")
            self.bos_id = tok.convert_tokens_to_ids("<|begin_text|>")
            self.gen_kwargs = {"num_steps": NUM_STEPS["huginn"]}
        elif name in INKLING:
            self.stop_ids = [tok.convert_tokens_to_ids("<|end_message|>"), tok.eos_token_id]
            self.pad_id = tok.pad_token_id
            self.bos_id = tok.bos_token_id
            self.gen_kwargs = {}
        else:
            _patch_ouro_cache(self._mod.UniversalTransformerCache)
            self.model.early_exit_step = self.model.config.total_ut_steps - 1
            self.stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self.pad_id = tok.pad_token_id
            self.bos_id = tok.bos_token_id
            self.gen_kwargs = {}

    @property
    def layers(self) -> torch.nn.ModuleList:
        """Decoder layers of the looped models whose layers are reused across loops (Ouro, Inkling)."""
        return self.model.model.language_model.layers if self.name in INKLING else self.model.model.layers

    @property
    def n_loops(self) -> int:
        if self.name in INKLING:
            return self.model.config.text_config.loop_num_passes
        return self.model.config.total_ut_steps

    @property
    def d_model(self) -> int:
        if self.name in INKLING:
            return self.model.config.text_config.hidden_size
        return self.model.config.hidden_size if self.name == "ouro" else self.model.config.n_embd

    def format_prompt(self, question: str, system: str | None = None) -> str:
        if self.tokenizer.chat_template is None:
            prefix = f"{system}\n\n" if system is not None else ""
            return f"{self.tokenizer.bos_token}{prefix}User: {question}\nAssistant:"
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question})
        if self.name in INKLING:
            return self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                      reasoning_effort=INKLING_EFFORT) + INKLING_ANSWER
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _gen_config(self, max_new_tokens, temperature, top_p) -> GenerationConfig:
        sample = temperature > 0
        return GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=sample,
            temperature=temperature if sample else None,
            top_p=top_p if sample else None,
            top_k=None,
            use_cache=True,
            eos_token_id=self.stop_ids,
            pad_token_id=self.pad_id,
            bos_token_id=self.bos_id,
            return_dict_in_generate=False,
        )

    def _decode(self, new_tokens: torch.Tensor) -> str:
        ids = new_tokens.tolist()
        for i, t in enumerate(ids):
            if t in self.stop_ids:
                ids = ids[:i]
                break
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        if self.tokenizer.chat_template is None:       # base model: stop where it drifts off
            text = text.split("\n\n")[0].split("\nUser:")[0]
        return text.strip()

    def pad(self, seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Left-padded batch for a forward pass: (ids, mask, offset of each row's first token)."""
        ids, mask = self._left_pad(seqs)
        return ids, mask, [ids.shape[1] - len(s) for s in seqs]

    def forward(self, input_ids: torch.Tensor, attn: torch.Tensor):
        """One teacher-forced forward pass over a batch from pad()."""
        if self.name in NUM_STEPS:                     # Huginn-style: pad keys masked via the patch
            self._mod.CausalSelfAttention.key_valid = attn.bool()
            try:
                return self.model(input_ids, num_steps=NUM_STEPS[self.name], use_cache=False)
            finally:
                self._mod.CausalSelfAttention.key_valid = None
        return self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)

    def _left_pad(self, seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, L - len(s):] = torch.tensor(s)
            mask[r, L - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        batch_size: int = 32,
        max_batch_tokens: int | None = None,
        seed: int = 0,
        progress=None,
        on_batch=None,
        **extra_model_kwargs,
    ) -> list[str]:
        """Sample one completion per formatted prompt. Returns outputs in input order.

        Batches hold at most `batch_size` prompts and, if set, at most `max_batch_tokens` of
        rows x (longest prompt + max_new_tokens), so long-prompt behaviors get smaller batches.
        """
        torch.manual_seed(seed)
        cfg = self._gen_config(max_new_tokens, temperature, top_p)
        encoded = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        outputs: list[str | None] = [None] * len(prompts)
        # Similar lengths per batch -> little padding.
        order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
        batches, cur = [], []
        for i in order:
            rows_if_added = len(cur) + 1
            cost = rows_if_added * (len(encoded[i]) + max_new_tokens)   # i is the longest so far
            if cur and (rows_if_added > batch_size or (max_batch_tokens and cost > max_batch_tokens)):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)

        for batch in batches:
            if on_batch is not None:
                on_batch(batch)
            input_ids, attn = self._left_pad([encoded[i] for i in batch])
            plen = input_ids.shape[1]
            if self.name in NUM_STEPS:
                gen_part = torch.ones((len(batch), max_new_tokens + 1), dtype=torch.bool, device=self.device)
                self._mod.CausalSelfAttention.key_valid = torch.cat([attn.bool(), gen_part], dim=1)
                try:
                    out = self.model.generate(input_ids, cfg, **self.gen_kwargs, **extra_model_kwargs)
                finally:
                    self._mod.CausalSelfAttention.key_valid = None
            else:
                out = self.model.generate(input_ids=input_ids, attention_mask=attn, generation_config=cfg,
                                          **extra_model_kwargs)
            for row, i in enumerate(batch):
                outputs[i] = self._decode(out[row, plen:])
            if progress is not None:
                progress.update(len(batch))
        return outputs  # type: ignore[return-value]
