"""Tokenize a plain-text corpus into train.bin, val.bin, and meta.pkl.

Supports character-level tokenization by default (building ``stoi`` and ``itos``)
and optional GPT-2 BPE tokenization via ``--bpe`` (using ``tiktoken``).
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def prepare_dataset(
    input_path: Path,
    out_dir: Path,
    use_bpe: bool = False,
    val_ratio: float = 0.1,
) -> Dict[str, Any]:
    """Tokenize ``input_path``, split into train/val binary arrays, and save ``meta.pkl``."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input corpus not found: {input_path}. "
            "Run `python data/ingest_pdf.py` to extract text from tinyshakespeare_input.pdf, "
            "or place a UTF-8 .txt corpus at data/input.txt."
        )

    raw_bytes = input_path.read_bytes()
    if raw_bytes.startswith(b"%PDF-"):
        raise ValueError(
            f"{input_path} appears to be a PDF file rather than plain text. "
            "Run `python data/ingest_pdf.py --pdf <file>` first to extract clean text."
        )

    text = raw_bytes.decode("utf-8")
    if len(text) < 100:
        raise ValueError(f"Corpus is too small ({len(text)} chars) to prepare a dataset.")

    split_idx = int(len(text) * (1.0 - val_ratio))
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    if use_bpe:
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError(
                "BPE tokenization requires `tiktoken`. Install it with `pip install tiktoken`."
            ) from exc

        enc = tiktoken.get_encoding("gpt2")
        train_ids: List[int] = enc.encode_ordinary(train_text)
        val_ids: List[int] = enc.encode_ordinary(val_text)
        vocab_size = enc.n_vocab
        dtype = np.uint16 if vocab_size <= 65535 else np.uint32
        meta: Dict[str, Any] = {
            "tokenizer": "bpe",
            "encoding_name": "gpt2",
            "vocab_size": vocab_size,
            "dtype": str(np.dtype(dtype)),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "total_chars": len(text),
            "source_file": str(input_path),
        }
    else:
        chars = sorted(set(text))
        vocab_size = len(chars)
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        train_ids = [stoi[ch] for ch in train_text]
        val_ids = [stoi[ch] for ch in val_text]
        dtype = np.uint16 if vocab_size <= 65535 else np.uint32
        meta = {
            "tokenizer": "char",
            "vocab_size": vocab_size,
            "stoi": stoi,
            "itos": itos,
            "dtype": str(np.dtype(dtype)),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "total_chars": len(text),
            "source_file": str(input_path),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    np.array(train_ids, dtype=dtype).tofile(out_dir / "train.bin")
    np.array(val_ids, dtype=dtype).tofile(out_dir / "val.bin")
    with open(out_dir / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    return meta


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Prepare train.bin, val.bin, and meta.pkl for Supra.")
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "data" / "input.txt",
        help="Path to plain-text UTF-8 corpus (default: ./data/input.txt).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "data",
        help="Directory to write train.bin, val.bin, and meta.pkl (default: ./data).",
    )
    parser.add_argument(
        "--bpe",
        action="store_true",
        help="Use GPT-2 BPE tokenization via tiktoken instead of character-level tokenization.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of corpus reserved for validation (default: 0.1).",
    )
    args = parser.parse_args()

    meta = prepare_dataset(
        input_path=args.input,
        out_dir=args.out_dir,
        use_bpe=args.bpe,
        val_ratio=args.val_ratio,
    )
    total_tokens = meta["train_tokens"] + meta["val_tokens"]
    print(f"Tokenizer:    {meta['tokenizer']}")
    print(f"Vocab size:   {meta['vocab_size']:,}")
    print(f"Train tokens: {meta['train_tokens']:,}")
    print(f"Val tokens:   {meta['val_tokens']:,}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Saved artifacts in {args.out_dir}")


if __name__ == "__main__":
    main()
