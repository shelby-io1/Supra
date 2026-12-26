"""Lightweight zero-dependency HTTP client for a local Ollama server."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


def _http_json(
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 120.0,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        detail = body
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and parsed.get("error"):
                detail = str(parsed["error"])
        except Exception:
            pass
        raise OllamaError(f"Ollama HTTP {exc.code}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {base_url}. Make sure Ollama is running (`ollama serve`)."
        ) from exc
    except TimeoutError as exc:
        raise OllamaError(f"Ollama request to {path} timed out after {timeout:.0f}s.") from exc


def ollama_status(base_url: str = DEFAULT_OLLAMA_URL) -> Dict[str, Any]:
    """Check if Ollama is running and return installed model names."""
    try:
        data = _http_json("/api/tags", payload=None, timeout=3.0, base_url=base_url)
        models_raw = data.get("models", [])
        models = [m.get("name", "") for m in models_raw if m.get("name")]
        return {
            "online": True,
            "base_url": base_url,
            "models": models,
            "error": None,
        }
    except OllamaError as exc:
        return {
            "online": False,
            "base_url": base_url,
            "models": [],
            "error": str(exc),
        }


def ollama_embed(
    texts: List[str],
    model: str = "nomic-embed-text",
    base_url: str = DEFAULT_OLLAMA_URL,
) -> List[List[float]]:
    """Generate dense embeddings via Ollama's /api/embed (with /api/embeddings fallback)."""
    if not texts:
        return []

    # Modern Ollama (>=0.1.48) supports batch /api/embed
    try:
        resp = _http_json(
            "/api/embed",
            payload={"model": model, "input": texts},
            timeout=120.0,
            base_url=base_url,
        )
        embeddings = resp.get("embeddings")
        if isinstance(embeddings, list) and len(embeddings) == len(texts):
            return [[float(v) for v in vec] for vec in embeddings]
    except OllamaError as exc:
        # Only fall back to legacy /api/embeddings on 404; re-raise model-not-found or connection errors
        if "HTTP 404" not in str(exc):
            raise

    # Legacy single-item /api/embeddings fallback
    out: List[List[float]] = []
    for text in texts:
        resp = _http_json(
            "/api/embeddings",
            payload={"model": model, "prompt": text},
            timeout=60.0,
            base_url=base_url,
        )
        vec = resp.get("embedding")
        if not isinstance(vec, list):
            raise OllamaError(f"Ollama did not return a valid embedding vector for model '{model}'.")
        out.append([float(v) for v in vec])
    return out


def ollama_chat(
    messages: List[Dict[str, str]],
    model: str = "llama3.2",
    temperature: float = 0.2,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> Dict[str, Any]:
    """Send a chat completion request to Ollama /api/chat and return text + timing stats."""
    t0 = time.perf_counter()
    resp = _http_json(
        "/api/chat",
        payload={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": float(temperature)},
        },
        timeout=180.0,
        base_url=base_url,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    msg = resp.get("message", {})
    content = str(msg.get("content", "")).strip()
    eval_count = int(resp.get("eval_count", 0) or 0)
    eval_duration_ns = int(resp.get("eval_duration", 0) or 0)
    tok_per_sec = (
        eval_count / (eval_duration_ns / 1e9)
        if eval_count > 0 and eval_duration_ns > 0
        else 0.0
    )
    return {
        "content": content,
        "model": resp.get("model", model),
        "latency_ms": round(elapsed_ms, 2),
        "tokens_generated": eval_count,
        "tokens_per_sec": round(tok_per_sec, 2),
    }
