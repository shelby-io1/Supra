"""Text generation and KV-cache benchmarking CLI for Supra checkpoints."""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch

from supra.attention import benchmark_kv_cache
from supra.config import SupraConfig
from supra.model import SupraGPT


def load_tokenizer(meta_path: Path) -> Tuple[Callable[[str], List[int]], Callable[[List[int]], str], Dict[str, Any]]:
    """Return (encode, decode, meta) from a prepared meta.pkl file."""
    with open(meta_path, "rb") as f:
        meta: Dict[str, Any] = pickle.load(f)

    if meta.get("tokenizer") == "bpe":
        import tiktoken

        enc = tiktoken.get_encoding(meta.get("encoding_name", "gpt2"))
        return (
            lambda s: enc.encode_ordinary(s),
            lambda ids: enc.decode(ids),
            meta,
        )

    stoi: Dict[str, int] = meta["stoi"]
    itos: Dict[int, str] = meta["itos"]
    fallback_id = stoi.get(" ", 0)

    def encode(text: str) -> List[int]:
        return [stoi.get(ch, fallback_id) for ch in text]

    def decode(ids: List[int]) -> str:
        return "".join(itos.get(int(i), "") for i in ids)

    return encode, decode, meta


def load_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[SupraGPT, Dict[str, Any]]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = SupraConfig.from_dict(ckpt["config"])
    model = SupraGPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate text or benchmark KV cache with a Supra checkpoint.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint file (e.g. runs/<run_id>/best.pt).")
    parser.add_argument("--meta", type=Path, default=None, help="Optional path to data/meta.pkl.")
    parser.add_argument("--prompt", type=str, default="ROMEO:\n", help="Prompt text to continue.")
    parser.add_argument("--max-tokens", type=int, default=200, help="Number of new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff (0 to disable).")
    parser.add_argument("--no-kv-cache", action="store_true", help="Disable KV cache during generation.")
    parser.add_argument("--benchmark-kv", action="store_true", help="Run KV-cache vs no-KV-cache timing benchmark.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)

    meta_path = args.meta
    if meta_path is None:
        ckpt_meta = ckpt.get("meta_path")
        if ckpt_meta and Path(ckpt_meta).exists():
            meta_path = Path(ckpt_meta)
        else:
            meta_path = repo_root / "data" / "meta.pkl"

    encode, decode, _ = load_tokenizer(meta_path)

    if args.benchmark_kv:
        result = benchmark_kv_cache(
            model=model,
            prompt_len=32,
            max_new_tokens=min(args.max_tokens, 256),
            device=device,
        )
        print("=== KV-Cache Benchmark ===")
        print(f"Device:         {result['device']}")
        print(f"Prompt tokens:  {result['prompt_len']}")
        print(f"New tokens:     {result['max_new_tokens']}")
        print(f"No KV cache:    {result['no_cache_tok_s']:8.2f} tok/s ({result['no_cache_ms']:.2f} ms)")
        print(f"With KV cache:  {result['kv_cache_tok_s']:8.2f} tok/s ({result['kv_cache_ms']:.2f} ms)")
        print(f"Speedup:        {result['speedup']:.2f}x")
        print()

    prompt_ids = encode(args.prompt)
    if not prompt_ids:
        prompt_ids = [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    use_kv = not args.no_kv_cache

    t0 = time.perf_counter()
    out_idx = model.generate(
        idx,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=top_k,
        use_kv_cache=use_kv,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tok_s = args.max_tokens / max(elapsed_ms / 1000.0, 1e-9)

    generated_text = decode(out_idx[0].tolist())
    print("=== Generated Output ===")
    print(generated_text)
    print("========================")
    print(
        f"Tokens: {args.max_tokens} | KV cache: {use_kv} | "
        f"Latency: {elapsed_ms:.1f} ms | Speed: {tok_s:.1f} tok/s"
    )


if __name__ == "__main__":
    main()
