"""Unit tests for SupraGPT tensor shapes, causal masking, initialization, KV cache, and overfit convergence."""

from __future__ import annotations

import math

import torch

from supra.config import SupraConfig
from supra.model import SupraGPT


def test_output_shapes_and_kv_cache_shapes() -> None:
    cfg = SupraConfig.debug(vocab_size=65)
    model = SupraGPT(cfg)
    model.eval()

    B, T = 4, 24
    idx = torch.randint(0, cfg.vocab_size, (B, T))
    targets = torch.randint(0, cfg.vocab_size, (B, T))

    logits, loss = model(idx, targets)
    assert logits.shape == (B, T, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0

    logits_c, loss_c, past_kvs = model(idx, targets, use_cache=True)
    assert logits_c.shape == (B, T, cfg.vocab_size)
    assert loss_c is not None
    assert len(past_kvs) == cfg.n_layer
    head_dim = cfg.n_embd // cfg.n_head
    for k, v in past_kvs:
        assert k.shape == (B, cfg.n_head, T, head_dim)
        assert v.shape == (B, cfg.n_head, T, head_dim)


def test_causal_mask_invariance() -> None:
    """Mutating token at position t+1 must not affect logits at positions <= t."""
    torch.manual_seed(0)
    cfg = SupraConfig.debug(vocab_size=65)
    cfg.dropout = 0.0
    model = SupraGPT(cfg)
    model.eval()

    B, T = 2, 16
    x = torch.randint(0, cfg.vocab_size, (B, T))
    with torch.no_grad():
        logits_orig, _ = model(x)

    for t in (0, 5, 10, T - 2):
        x_mut = x.clone()
        x_mut[:, t + 1] = (x_mut[:, t + 1] + 1) % cfg.vocab_size
        with torch.no_grad():
            logits_mut, _ = model(x_mut)
        diff = (logits_orig[:, : t + 1, :] - logits_mut[:, : t + 1, :]).abs().max().item()
        assert diff < 1e-6, f"Causal leakage detected at t={t}: max diff={diff}"


def test_step_zero_loss_near_ln_vocab() -> None:
    """Initial cross-entropy loss at step 0 should be close to ln(vocab_size)."""
    torch.manual_seed(42)
    vocab_size = 65
    cfg = SupraConfig.debug(vocab_size=vocab_size)
    model = SupraGPT(cfg)
    model.eval()

    idx = torch.randint(0, vocab_size, (8, 32))
    targets = torch.randint(0, vocab_size, (8, 32))
    with torch.no_grad():
        _, loss = model(idx, targets)

    assert loss is not None
    expected = math.log(vocab_size)
    assert abs(loss.item() - expected) < 0.35, (
        f"Expected step-0 loss near ln({vocab_size})={expected:.3f}, got {loss.item():.3f}"
    )


def test_single_batch_overfit_convergence() -> None:
    """Model should memorize a single fixed batch quickly, driving loss well below 0.2."""
    torch.manual_seed(7)
    cfg = SupraConfig(
        vocab_size=32,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=64,
        dropout=0.0,
        bias=False,
    )
    model = SupraGPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    model.train()
    initial_loss = None
    final_loss = None
    for step in range(120):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = loss.item()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < 0.15, f"Failed to overfit 1 batch: initial={initial_loss:.4f}, final={final_loss:.4f}"


def test_kv_cache_matches_no_cache_greedy() -> None:
    """Greedy generation with KV cache must match non-cached generation token-for-token."""
    torch.manual_seed(123)
    cfg = SupraConfig.debug(vocab_size=40)
    cfg.dropout = 0.0
    model = SupraGPT(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 12))
    out_no_cache = model.generate(prompt.clone(), max_new_tokens=20, temperature=0.0, use_kv_cache=False)
    out_kv_cache = model.generate(prompt.clone(), max_new_tokens=20, temperature=0.0, use_kv_cache=True)
    assert torch.equal(out_no_cache, out_kv_cache), "KV-cached greedy decoding diverged from non-cached decoding."
