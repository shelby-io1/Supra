"""Supra: From-scratch decoder-only mini GPT engine in PyTorch."""

from supra.attention import CausalSelfAttention, benchmark_kv_cache
from supra.config import SupraConfig
from supra.metrics import ThroughputTracker, estimate_flops_per_step, perplexity
from supra.model import Block, SupraGPT

__all__ = [
    "SupraConfig",
    "CausalSelfAttention",
    "benchmark_kv_cache",
    "Block",
    "SupraGPT",
    "perplexity",
    "estimate_flops_per_step",
    "ThroughputTracker",
]
