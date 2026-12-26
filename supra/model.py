"""Decoder-only Transformer (SupraGPT) with Pre-Norm blocks and KV-cached generation."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from supra.attention import CausalSelfAttention, KVCache
from supra.config import SupraConfig


class MLP(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, config: SupraConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Pre-Norm Transformer decoder block with residual connections."""

    def __init__(self, config: SupraConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        attn_out, present_kv = self.attn(self.ln_1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


class SupraGPT(nn.Module):
    """From-scratch decoder-only mini GPT language model."""

    def __init__(self, config: SupraConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),
                "wpe": nn.Embedding(config.block_size, config.n_embd),
                "drop": nn.Dropout(config.dropout),
                "h": nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                "ln_f": nn.LayerNorm(config.n_embd, bias=config.bias),
            }
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying between token embedding and output projection
        self.transformer["wte"].weight = self.lm_head.weight

        # Apply GPT-2 style initialization
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2.0 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = True) -> int:
        """Return parameter count (optionally excluding positional embeddings)."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer["wpe"].weight.numel()
        return n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | Tuple[torch.Tensor, Optional[torch.Tensor], List[KVCache]]:
        """Forward pass through SupraGPT.

        Args:
            idx: Token indices of shape ``(B, T)``.
            targets: Optional target token indices of shape ``(B, T)``.
            past_kvs: Optional list of per-layer KV caches.
            use_cache: When True, returns ``(logits, loss, present_kvs)``.

        Returns:
            ``(logits, loss)`` by default, or ``(logits, loss, present_kvs)`` if ``use_cache=True``.
        """
        device = idx.device
        _, T = idx.size()

        past_len = 0
        if past_kvs is not None and len(past_kvs) > 0:
            past_len = past_kvs[0][0].size(2)

        if past_len + T > self.config.block_size:
            raise ValueError(
                f"Sequence length {past_len + T} exceeds block_size {self.config.block_size}."
            )

        pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=device)
        tok_emb = self.transformer["wte"](idx)
        pos_emb = self.transformer["wpe"](pos)
        x = self.transformer["drop"](tok_emb + pos_emb)

        present_kvs: List[KVCache] = []
        for layer_idx, block in enumerate(self.transformer["h"]):
            layer_past = past_kvs[layer_idx] if past_kvs is not None else None
            x, present_kv = block(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache and present_kv is not None:
                present_kvs.append(present_kv)

        x = self.transformer["ln_f"](x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively sample ``max_new_tokens`` tokens continuing ``idx``."""
        self.eval()
        if max_new_tokens <= 0:
            return idx

        def _sample_next(step_logits: torch.Tensor) -> torch.Tensor:
            if temperature <= 0.0:
                return torch.argmax(step_logits, dim=-1, keepdim=True)
            scaled = step_logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, scaled.size(-1))
                top_vals, _ = torch.topk(scaled, k)
                scaled = scaled.masked_fill(scaled < top_vals[:, [-1]], float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1)

        if not use_kv_cache:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.block_size :]
                logits, _ = self(idx_cond)
                idx_next = _sample_next(logits[:, -1, :])
                idx = torch.cat((idx, idx_next), dim=1)
            return idx

        # KV-cached decoding: prefill prompt once, then decode one token at a time
        idx_cond = idx[:, -self.config.block_size :]
        logits, _, past_kvs = self(idx_cond, use_cache=True)
        idx_next = _sample_next(logits[:, -1, :])
        idx = torch.cat((idx, idx_next), dim=1)

        for _ in range(max_new_tokens - 1):
            # If cache is full at block_size, re-prefill the latest sliding window so positional embeddings remain valid
            if past_kvs[0][0].size(2) >= self.config.block_size:
                window = idx[:, -(self.config.block_size - 1) :]
                logits, _, past_kvs = self(window, use_cache=True)
            else:
                logits, _, past_kvs = self(idx_next, past_kvs=past_kvs, use_cache=True)
            idx_next = _sample_next(logits[:, -1, :])
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
