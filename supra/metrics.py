"""Training and inference telemetry helpers for Supra."""

from __future__ import annotations

import math
import time
from typing import Dict, Optional

from supra.config import SupraConfig


def perplexity(loss: float) -> float:
    """Compute perplexity exp(loss) with overflow protection."""
    return math.exp(min(float(loss), 80.0))


def estimate_flops_per_step(
    config: SupraConfig,
    batch_size: int,
    seq_len: Optional[int] = None,
    non_embedding_params: Optional[int] = None,
) -> float:
    """Estimate forward + backward FLOPs for one training step (PaLM / Chinchilla convention).

    Formula per token: ``6 * N + 12 * L * H * Q * T``
    where ``N`` is non-embedding parameter count, ``L=n_layer``, ``H=n_head``,
    ``Q=n_embd//n_head``, and ``T=seq_len``.
    """
    T = seq_len if seq_len is not None else config.block_size
    if non_embedding_params is None:
        # Approximate non-embedding parameters: 12 * L * d^2 + V * d
        non_embedding_params = (
            12 * config.n_layer * (config.n_embd ** 2)
            + config.vocab_size * config.n_embd
        )
    L = config.n_layer
    H = config.n_head
    Q = config.n_embd // config.n_head
    flops_per_token = 6.0 * non_embedding_params + 12.0 * L * H * Q * T
    return flops_per_token * batch_size * T


class ThroughputTracker:
    """Tracks step latency, tokens/sec, and estimated GFLOPs/sec over a training window."""

    def __init__(self, flops_per_step: float, tokens_per_step: int) -> None:
        self.flops_per_step = flops_per_step
        self.tokens_per_step = tokens_per_step
        self._start_time = time.perf_counter()
        self._steps = 0

    def reset(self) -> None:
        self._start_time = time.perf_counter()
        self._steps = 0

    def step(self, count: int = 1) -> None:
        self._steps += count

    def summary(self) -> Dict[str, float]:
        elapsed = max(time.perf_counter() - self._start_time, 1e-9)
        steps = max(self._steps, 1)
        ms_per_step = (elapsed / steps) * 1000.0
        tokens_per_sec = (self.tokens_per_step * steps) / elapsed
        gflops_per_sec = ((self.flops_per_step * steps) / elapsed) / 1e9
        return {
            "ms_per_step": round(ms_per_step, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "gflops_per_sec": round(gflops_per_sec, 2),
        }
