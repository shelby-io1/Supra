"""Train SupraGPT on prepared train.bin / val.bin datasets.

Features:
- AdamW with decoupled weight decay (no decay on LayerNorm/biases)
- Linear warmup + cosine learning rate decay
- Gradient norm clipping
- Periodic train/val loss & perplexity evaluation
- Saves best checkpoint (`best.pt`), `run_config.json`, and `metrics.jsonl` under `runs/<run_id>/`.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from supra.config import SupraConfig
from supra.metrics import ThroughputTracker, estimate_flops_per_step, perplexity
from supra.model import SupraGPT


def load_meta(data_dir: Path) -> Dict[str, Any]:
    meta_path = data_dir / "meta.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {meta_path}. Run `python data/prepare.py` first."
        )
    with open(meta_path, "rb") as f:
        return pickle.load(f)


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset split too small ({len(data)} tokens) for block_size={block_size}."
        )
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: SupraGPT,
    train_data: np.ndarray,
    val_data: np.ndarray,
    eval_iters: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            assert loss is not None
            losses[k] = loss.item()
        out[split_name] = float(losses.mean().item())
    model.train()
    return out


def get_lr(
    step: int,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_steps = max(max_steps - warmup_steps, 1)
    decay_ratio = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


def configure_optimizer(
    model: SupraGPT,
    weight_decay: float,
    lr: float,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    decay_params = []
    nodecay_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train a SupraGPT language model.")
    parser.add_argument("--preset", choices=["debug", "baseline"], default="debug", help="Model config preset.")
    parser.add_argument("--run-id", type=str, default=None, help="Run directory name under runs/.")
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data", help="Directory with train.bin/val.bin/meta.pkl.")
    parser.add_argument("--runs-dir", type=Path, default=repo_root / "runs", help="Output directory for runs.")
    parser.add_argument("--max-steps", type=int, default=400, help="Total training steps.")
    parser.add_argument("--batch-size", type=int, default=32, help="Micro-batch size.")
    parser.add_argument("--eval-interval", type=int, default=50, help="Steps between train/val evaluations.")
    parser.add_argument("--eval-iters", type=int, default=15, help="Batches averaged per evaluation.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="Final cosine-decayed learning rate.")
    parser.add_argument("--warmup-steps", type=int, default=40, help="Linear warmup steps.")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="AdamW weight decay.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 norm clip (0 to disable).")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    # Optional config overrides
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.device)
    meta = load_meta(args.data_dir)
    vocab_size = int(meta["vocab_size"])
    dtype = np.dtype(meta.get("dtype", "uint16"))

    train_data = np.memmap(args.data_dir / "train.bin", dtype=dtype, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=dtype, mode="r")

    config = SupraConfig.from_preset(args.preset, vocab_size=vocab_size)
    if args.block_size is not None:
        config.block_size = args.block_size
    if args.n_layer is not None:
        config.n_layer = args.n_layer
    if args.n_head is not None:
        config.n_head = args.n_head
    if args.n_embd is not None:
        config.n_embd = args.n_embd
    if args.dropout is not None:
        config.dropout = args.dropout
    config.__post_init__()

    model = SupraGPT(config).to(device)
    n_params_non_emb = model.num_parameters(non_embedding=True)
    n_params_total = model.num_parameters(non_embedding=False)
    optimizer = configure_optimizer(model, weight_decay=args.weight_decay, lr=args.lr)

    run_id = args.run_id or f"{args.preset}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    best_ckpt_path = run_dir / "best.pt"
    run_config_path = run_dir / "run_config.json"

    flops_per_step = estimate_flops_per_step(
        config=config,
        batch_size=args.batch_size,
        seq_len=config.block_size,
        non_embedding_params=n_params_non_emb,
    )
    tokens_per_step = args.batch_size * config.block_size

    created_at = datetime.now(timezone.utc).isoformat()
    run_summary: Dict[str, Any] = {
        "run_id": run_id,
        "preset": args.preset,
        "created_at": created_at,
        "device": str(device),
        "tokenizer": meta.get("tokenizer", "char"),
        "config": config.to_dict(),
        "num_parameters": n_params_total,
        "num_parameters_non_embedding": n_params_non_emb,
        "flops_per_step": flops_per_step,
        "train_args": {
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "eval_interval": args.eval_interval,
            "eval_iters": args.eval_iters,
            "seed": args.seed,
        },
    }
    run_config_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print(f"Supra training | run_id={run_id} | preset={args.preset} | device={device}")
    print(
        f"Config: L={config.n_layer}, H={config.n_head}, D={config.n_embd}, "
        f"T={config.block_size}, V={config.vocab_size} | params={n_params_total:,}"
    )
    print(f"Estimated FLOPs/step: {flops_per_step:.3e} | tokens/step: {tokens_per_step:,}")

    best_val_loss = float("inf")
    t_train_start = time.perf_counter()
    tracker = ThroughputTracker(flops_per_step=flops_per_step, tokens_per_step=tokens_per_step)

    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        for step in range(args.max_steps + 1):
            current_lr = get_lr(step, args.max_steps, args.lr, args.min_lr, args.warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr

            should_eval = (step % args.eval_interval == 0) or (step == args.max_steps)
            if should_eval:
                losses = estimate_loss(
                    model=model,
                    train_data=train_data,
                    val_data=val_data,
                    eval_iters=args.eval_iters,
                    batch_size=args.batch_size,
                    block_size=config.block_size,
                    device=device,
                )
                train_loss = losses["train"]
                val_loss = losses["val"]
                train_ppl = perplexity(train_loss)
                val_ppl = perplexity(val_loss)
                perf = tracker.summary() if step > 0 else {"ms_per_step": 0.0, "tokens_per_sec": 0.0, "gflops_per_sec": 0.0}
                elapsed = round(time.perf_counter() - t_train_start, 2)

                record = {
                    "step": step,
                    "train_loss": round(train_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "train_ppl": round(train_ppl, 3),
                    "val_ppl": round(val_ppl, 3),
                    "lr": round(current_lr, 8),
                    "tokens_per_sec": perf["tokens_per_sec"],
                    "ms_per_step": perf["ms_per_step"],
                    "gflops_per_sec": perf["gflops_per_sec"],
                    "flops_per_step": flops_per_step,
                    "elapsed_sec": elapsed,
                }
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()

                saved_tag = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    checkpoint = {
                        "run_id": run_id,
                        "step": step,
                        "best_val_loss": best_val_loss,
                        "val_perplexity": val_ppl,
                        "config": config.to_dict(),
                        "num_parameters": n_params_total,
                        "num_parameters_non_embedding": n_params_non_emb,
                        "tokenizer": meta.get("tokenizer", "char"),
                        "meta_path": str((args.data_dir / "meta.pkl").resolve()),
                        "created_at": created_at,
                        "model_state_dict": model.state_dict(),
                    }
                    torch.save(checkpoint, best_ckpt_path)
                    saved_tag = " [saved best.pt]"

                print(
                    f"step {step:4d}/{args.max_steps} | "
                    f"train {train_loss:.4f} (ppl {train_ppl:6.2f}) | "
                    f"val {val_loss:.4f} (ppl {val_ppl:6.2f}) | "
                    f"lr {current_lr:.2e} | {perf['tokens_per_sec']:7.1f} tok/s{saved_tag}"
                )
                tracker.reset()

            if step == args.max_steps:
                break

            xb, yb = get_batch(train_data, args.batch_size, config.block_size, device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(xb, yb)
            assert loss is not None
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            tracker.step()

    # Update run_config.json with final summary stats
    run_summary["best_val_loss"] = round(best_val_loss, 5)
    run_summary["best_val_ppl"] = round(perplexity(best_val_loss), 3)
    run_summary["final_step"] = args.max_steps
    run_summary["elapsed_sec"] = round(time.perf_counter() - t_train_start, 2)
    run_config_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Done. Best val loss: {best_val_loss:.4f} | Artifacts saved to {run_dir}")


if __name__ == "__main__":
    main()
