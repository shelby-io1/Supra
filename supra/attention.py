"""Multi-head Causal Self-Attention with optional KV-cache and benchmark helper."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from supra.config import SupraConfig

if TYPE_CHECKING:
    from supra.model import SupraGPT

KVCache = Tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention with scaled dot-product and KV-cache support."""

    def __init__(self, config: SupraConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.dropout = config.dropout

        # Combined Q, K, V projection and output projection
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular causal mask buffer
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        """Compute causal self-attention.

        Args:
            x: Input tensor of shape ``(B, T, C)``.
            past_kv: Optional tuple ``(past_k, past_v)`` each of shape ``(B, n_head, T_past, head_dim)``.
            use_cache: When True, return updated ``(k, v)`` cache clipped to ``block_size``.

        Returns:
            ``(y, present_kv)`` where ``y`` has shape ``(B, T, C)``.
        """
        B, T, C = x.size()

        # Project to Q, K, V and split heads -> (B, n_head, T, head_dim)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(2)
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            # Keep KV cache within block_size for sliding-window decoding
            if k.size(2) > self.block_size:
                k = k[:, :, -self.block_size :, :]
                v = v[:, :, -self.block_size :, :]
                past_len = k.size(2) - T

        present_kv: Optional[KVCache] = (k, v) if use_cache else None
        total_len = k.size(2)

        # Scaled dot-product attention: (B, n_head, T, head_dim) @ (B, n_head, head_dim, total_len)
        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale

        # Apply causal mask: query at offset (past_len + i) can attend to keys <= (past_len + i)
        if past_kv is None:
            mask = self.causal_mask[:, :, :T, :total_len]
            att = att.masked_fill(~mask, float("-inf"))
        elif T > 1:
            q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            mask = k_pos <= q_pos
            att = att.masked_fill(~mask.view(1, 1, T, total_len), float("-inf"))
        # When past_kv is provided and T == 1, the single new query can attend to all cached keys + itself.

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, present_kv


@torch.no_grad()
def benchmark_kv_cache(
    model: "SupraGPT",
    prompt_len: int = 32,
    max_new_tokens: int = 128,
    device: Optional[torch.device] = None,
    warmup_tokens: int = 16,
) -> Dict[str, float | int | str]:
    """Benchmark autoregressive decoding speed with and without KV cache."""
    model.eval()
    dev = device or next(model.parameters()).device
    effective_prompt_len = max(1, min(prompt_len, model.config.block_size - 1))

    prompt = torch.randint(
        0,
        model.config.vocab_size,
        (1, effective_prompt_len),
        dtype=torch.long,
        device=dev,
    )

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    # Warmup both paths so JIT/allocator overhead does not skew timing
    if warmup_tokens > 0:
        _ = model.generate(prompt, max_new_tokens=warmup_tokens, temperature=1.0, top_k=20, use_kv_cache=False)
        _ = model.generate(prompt, max_new_tokens=warmup_tokens, temperature=1.0, top_k=20, use_kv_cache=True)
        _sync()

    # Without KV cache
    _sync()
    t0 = time.perf_counter()
    _ = model.generate(prompt, max_new_tokens=max_new_tokens, temperature=1.0, top_k=20, use_kv_cache=False)
    _sync()
    no_cache_sec = max(time.perf_counter() - t0, 1e-9)

    # With KV cache
    _sync()
    t1 = time.perf_counter()
    _ = model.generate(prompt, max_new_tokens=max_new_tokens, temperature=1.0, top_k=20, use_kv_cache=True)
    _sync()
    kv_cache_sec = max(time.perf_counter() - t1, 1e-9)

    no_cache_tok_s = max_new_tokens / no_cache_sec
    kv_cache_tok_s = max_new_tokens / kv_cache_sec
    speedup = kv_cache_tok_s / no_cache_tok_s if no_cache_tok_s > 0 else 1.0

    return {
        "device": str(dev),
        "prompt_len": effective_prompt_len,
        "max_new_tokens": max_new_tokens,
        "no_cache_ms": round(no_cache_sec * 1000.0, 2),
        "kv_cache_ms": round(kv_cache_sec * 1000.0, 2),
        "no_cache_tok_s": round(no_cache_tok_s, 2),
        "kv_cache_tok_s": round(kv_cache_tok_s, 2),
        "speedup": round(speedup, 2),
    }
