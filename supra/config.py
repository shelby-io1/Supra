"""Model configuration and presets for Supra."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class SupraConfig:
    """Hyperparameters for the Supra decoder-only Transformer."""

    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = False

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})."
            )
        if self.block_size <= 0 or self.vocab_size <= 0:
            raise ValueError("block_size and vocab_size must be positive integers.")

    @classmethod
    def debug(cls, vocab_size: int = 65) -> "SupraConfig":
        """Compact preset for fast CPU training, smoke tests, and local demos."""
        return cls(
            vocab_size=vocab_size,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=128,
            dropout=0.1,
            bias=False,
        )

    @classmethod
    def baseline(cls, vocab_size: int = 65) -> "SupraConfig":
        """Standard Tiny Shakespeare preset (~10.7M params)."""
        return cls(
            vocab_size=vocab_size,
            block_size=256,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.2,
            bias=False,
        )

    @classmethod
    def from_preset(cls, preset: str, vocab_size: int = 65) -> "SupraConfig":
        name = preset.lower().strip()
        if name == "debug":
            return cls.debug(vocab_size=vocab_size)
        if name == "baseline":
            return cls.baseline(vocab_size=vocab_size)
        raise ValueError(f"Unknown preset '{preset}'. Choose 'debug' or 'baseline'.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SupraConfig":
        valid_fields = {
            "vocab_size",
            "block_size",
            "n_layer",
            "n_head",
            "n_embd",
            "dropout",
            "bias",
        }
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
