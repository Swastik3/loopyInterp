"""
Loading and batched sampling for the two looped models.

- Huginn (tomg-group-umd/huginn-0125): recurrence fixed at NUM_STEPS["huginn"]. Its forward pass
  ignores attention masks, so we patch its attention to apply a key-padding mask (see
  _patch_huginn_attention) and batch left-padded prompts. Needs transformers 4.53.x.
- Ouro (ByteDance/Ouro-2.6B): all 4 loops always run; we pin the logits to the final loop
  (early_exit_step = total_ut_steps - 1) so bf16 rounding of the exit CDF can't pick an earlier one.
  Standard left-padded batching with an attention mask. Needs transformers 4.54.x + _patch_ouro_cache.
"""
from __future__ import annotations

import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_IDS = {
    "huginn": "tomg-group-umd/huginn-0125",
    "ouro": "ByteDance/Ouro-2.6B",
}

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


def _patch_huginn_attention(mod) -> None:
    """Give Huginn's attention a key-padding mask so left-padded batches are exact.

    Huginn's forward drops attention masks and runs causal SDPA. Its RoPE only sees relative
    positions, so left padding is harmless once pad *keys* are masked. When
    `CausalSelfAttention.key_valid` (bool, [batch, max_len]) is set, attention uses
    causal & key_valid, plus each position always attends to itself so pad rows are never
    fully masked (which would put NaNs into the KV cache). With key_valid None, the original
    code path runs unchanged.
    """
    attn_cls = mod.CausalSelfAttention
    if getattr(attn_cls, "_padmask_patched", False):
        return
    original_forward = attn_cls.forward
    apply_rotary = mod.apply_rotary_emb_complex_like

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
        q, k = apply_rotary(q, k, freqs_cis=freqs_cis)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, block_idx)
        K = k.shape[2]
        q_pos = torch.arange(K - S, K, device=x.device)
        k_pos = torch.arange(K, device=x.device)
        causal = k_pos[None, :] <= q_pos[:, None]                   # [S, K]
        is_self = k_pos[None, :] == q_pos[:, None]
        allowed = (causal[None] & key_valid[:, None, :K]) | is_self[None]  # [B, S, K]
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None])
        y = y.transpose(1, 2).reshape(B, S, E).contiguous()
        return self.proj(y)

    attn_cls.key_valid = None
    attn_cls.forward = forward
    attn_cls._padmask_patched = True


class LoopedLM:
    def __init__(self, name: str, device: str = "cuda"):
        self.name = name
        hf_id = MODEL_IDS[name]
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(device).eval()
        self.device = device
        tok = self.tokenizer
        self._mod = sys.modules[type(self.model).__module__]

        if name == "huginn":
            _patch_huginn_attention(self._mod)
            self.stop_ids = [tok.convert_tokens_to_ids(t) for t in ("<|end_text|>", "<|end_turn|>")]
            self.pad_id = tok.convert_tokens_to_ids("<|pad|>")
            self.bos_id = tok.convert_tokens_to_ids("<|begin_text|>")
            self.gen_kwargs = {"num_steps": NUM_STEPS["huginn"]}
        else:
            _patch_ouro_cache(self._mod.UniversalTransformerCache)
            self.model.early_exit_step = self.model.config.total_ut_steps - 1
            self.stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self.pad_id = tok.pad_token_id
            self.bos_id = tok.bos_token_id
            self.gen_kwargs = {}

    def format_prompt(self, question: str, system: str | None = None) -> str:
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question})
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
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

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
        seed: int = 0,
        progress=None,
        **extra_model_kwargs,
    ) -> list[str]:
        """Sample one completion per formatted prompt. Returns outputs in input order."""
        torch.manual_seed(seed)
        cfg = self._gen_config(max_new_tokens, temperature, top_p)
        encoded = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        outputs: list[str | None] = [None] * len(prompts)
        # Similar lengths per batch -> little padding.
        order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
        batches = [order[j:j + batch_size] for j in range(0, len(order), batch_size)]

        for batch in batches:
            input_ids, attn = self._left_pad([encoded[i] for i in batch])
            plen = input_ids.shape[1]
            if self.name == "huginn":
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
