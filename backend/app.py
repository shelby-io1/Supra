"""FastAPI local API server for Supra checkpoints, metrics, dataset prep, generation, and KV benchmarks."""

from __future__ import annotations

import base64
import json
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agent import SupraAgent
from backend.evals import RAGEvalRunner
from backend.ollama_client import OllamaError, ollama_status
from backend.rag import RAGPipeline
from data.ingest_pdf import ingest_pdf
from data.prepare import prepare_dataset
from mcp_server.tools import SupraToolRegistry, ToolError
from supra.attention import benchmark_kv_cache
from supra.config import SupraConfig
from supra.model import SupraGPT

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
RAG_INDEX_DIR = DATA_DIR / "rag_index"
RAG_EVAL_DIR = DATA_DIR / "rag_evals"
DEFAULT_PDF = REPO_ROOT / "tinyshakespeare_input.pdf"
RAG = RAGPipeline(index_dir=RAG_INDEX_DIR)
EVAL_RUNNER = RAGEvalRunner(rag=RAG, eval_dir=RAG_EVAL_DIR)
MCP_REGISTRY = SupraToolRegistry(repo_root=REPO_ROOT, rag=RAG, eval_runner=EVAL_RUNNER)
AGENT = SupraAgent(registry=MCP_REGISTRY)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = resolve_device()

# Cache loaded models by run_id -> (ckpt_mtime, model, ckpt_meta)
_MODEL_CACHE: Dict[str, Tuple[float, SupraGPT, Dict[str, Any]]] = {}

app = FastAPI(
    title="Supra API",
    description="Local API for Supra mini-GPT checkpoints, training telemetry, corpus preparation, and text generation.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    run_id: str = Field(..., description="Run directory name under runs/.")
    prompt: str = Field(default="ROMEO:\n", max_length=2048)
    max_tokens: int = Field(default=160, ge=1, le=1024)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(default=40, ge=0, le=500)
    use_kv_cache: bool = Field(default=True)


class BenchmarkRequest(BaseModel):
    run_id: Optional[str] = Field(default=None, description="Optional run_id to benchmark; defaults to debug preset.")
    preset: str = Field(default="debug", description="Preset to use if run_id is not supplied.")
    prompt_len: int = Field(default=32, ge=4, le=128)
    max_new_tokens: int = Field(default=96, ge=16, le=256)


class CorpusPrepareRequest(BaseModel):
    ingest_from_pdf: bool = Field(default=False, description="Extract data/input.txt from tinyshakespeare_input.pdf first.")
    use_bpe: bool = Field(default=False, description="Use GPT-2 BPE tokenizer instead of char-level.")


def _load_tokenizer(meta_path: Path) -> Tuple[Callable[[str], List[int]], Callable[[List[int]], str], Dict[str, Any]]:
    if not meta_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Tokenizer metadata not found at {meta_path}. Prepare the dataset first.",
        )
    with open(meta_path, "rb") as f:
        meta: Dict[str, Any] = pickle.load(f)

    if meta.get("tokenizer") == "bpe":
        try:
            import tiktoken
        except ImportError as exc:
            raise HTTPException(status_code=500, detail="tiktoken is required for BPE checkpoints.") from exc
        enc = tiktoken.get_encoding(meta.get("encoding_name", "gpt2"))
        return (lambda s: enc.encode_ordinary(s)), (lambda ids: enc.decode(ids)), meta

    stoi: Dict[str, int] = meta["stoi"]
    itos: Dict[int, str] = meta["itos"]
    fallback_id = stoi.get(" ", 0)
    return (
        lambda s: [stoi.get(ch, fallback_id) for ch in s],
        lambda ids: "".join(itos.get(int(i), "") for i in ids),
        meta,
    )


def _read_metrics_jsonl(metrics_path: Path) -> List[Dict[str, Any]]:
    if not metrics_path.exists():
        return []
    points: List[Dict[str, Any]] = []
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                points.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return points


def _get_run_summary(run_dir: Path) -> Dict[str, Any]:
    run_id = run_dir.name
    ckpt_path = run_dir / "best.pt"
    cfg_path = run_dir / "run_config.json"
    metrics_path = run_dir / "metrics.jsonl"

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "has_checkpoint": ckpt_path.exists(),
        "checkpoint_bytes": ckpt_path.stat().st_size if ckpt_path.exists() else 0,
        "has_metrics": metrics_path.exists(),
    }

    if cfg_path.exists():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            summary.update(cfg_data)
        except json.JSONDecodeError:
            pass
    elif ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        summary["config"] = ckpt.get("config", {})
        summary["num_parameters"] = ckpt.get("num_parameters")
        summary["best_val_loss"] = ckpt.get("best_val_loss")
        summary["best_val_ppl"] = ckpt.get("val_perplexity")
        summary["created_at"] = ckpt.get("created_at")

    points = _read_metrics_jsonl(metrics_path)
    summary["metric_points"] = len(points)
    if points:
        last = points[-1]
        summary["latest_step"] = last.get("step")
        summary["latest_train_loss"] = last.get("train_loss")
        summary["latest_val_loss"] = last.get("val_loss")
        summary["latest_val_ppl"] = last.get("val_ppl")
        if "best_val_loss" not in summary or summary["best_val_loss"] is None:
            best_pt = min(points, key=lambda p: p.get("val_loss", float("inf")))
            summary["best_val_loss"] = best_pt.get("val_loss")
            summary["best_val_ppl"] = best_pt.get("val_ppl")

    return summary


def _load_model_for_run(run_id: str) -> Tuple[SupraGPT, Dict[str, Any]]:
    run_dir = RUNS_DIR / run_id
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found for run '{run_id}'.")

    mtime = ckpt_path.stat().st_mtime
    cached = _MODEL_CACHE.get(run_id)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2]

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    config = SupraConfig.from_dict(ckpt["config"])
    model = SupraGPT(config).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _MODEL_CACHE[run_id] = (mtime, model, ckpt)
    return model, ckpt


def _build_corpus_status() -> Dict[str, Any]:
    input_path = DATA_DIR / "input.txt"
    train_bin = DATA_DIR / "train.bin"
    val_bin = DATA_DIR / "val.bin"
    meta_path = DATA_DIR / "meta.pkl"

    meta_summary: Optional[Dict[str, Any]] = None
    if meta_path.exists():
        try:
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            meta_summary = {
                "tokenizer": meta.get("tokenizer", "char"),
                "vocab_size": meta.get("vocab_size"),
                "train_tokens": meta.get("train_tokens"),
                "val_tokens": meta.get("val_tokens"),
                "total_chars": meta.get("total_chars"),
                "dtype": meta.get("dtype"),
            }
        except Exception:
            meta_summary = None

    preview = ""
    input_lines = 0
    if input_path.exists():
        text = input_path.read_text(encoding="utf-8", errors="replace")
        preview = text[:420]
        input_lines = text.count("\n")

    return {
        "pdf_exists": DEFAULT_PDF.exists(),
        "pdf_path": str(DEFAULT_PDF.name),
        "pdf_bytes": DEFAULT_PDF.stat().st_size if DEFAULT_PDF.exists() else 0,
        "input_txt_exists": input_path.exists(),
        "input_txt_bytes": input_path.stat().st_size if input_path.exists() else 0,
        "input_txt_lines": input_lines,
        "train_bin_exists": train_bin.exists(),
        "val_bin_exists": val_bin.exists(),
        "meta_pkl_exists": meta_path.exists(),
        "ready_for_training": train_bin.exists() and val_bin.exists() and meta_path.exists(),
        "meta": meta_summary,
        "preview": preview,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    runs_count = len([p for p in RUNS_DIR.iterdir() if p.is_dir()]) if RUNS_DIR.exists() else 0
    corpus = _build_corpus_status()
    return {
        "status": "ok",
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "runs_count": runs_count,
        "corpus_ready": corpus["ready_for_training"],
    }


@app.get("/runs")
def list_runs() -> Dict[str, Any]:
    if not RUNS_DIR.exists():
        return {"runs": []}
    run_dirs = sorted(
        [p for p in RUNS_DIR.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return {"runs": [_get_run_summary(d) for d in run_dirs]}


@app.get("/runs/{run_id}/metrics")
def get_run_metrics(run_id: str) -> Dict[str, Any]:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    points = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    return {
        "run_id": run_id,
        "summary": _get_run_summary(run_dir),
        "points": points,
    }


@app.post("/generate")
def generate_text(req: GenerateRequest) -> Dict[str, Any]:
    model, ckpt = _load_model_for_run(req.run_id)

    ckpt_meta = ckpt.get("meta_path")
    meta_path = Path(ckpt_meta) if ckpt_meta and Path(ckpt_meta).exists() else (DATA_DIR / "meta.pkl")
    encode, decode, _ = _load_tokenizer(meta_path)

    prompt_ids = encode(req.prompt)
    if not prompt_ids:
        prompt_ids = [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)

    top_k = req.top_k if req.top_k and req.top_k > 0 else None

    t0 = time.perf_counter()
    out_idx = model.generate(
        idx,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
        top_k=top_k,
        use_kv_cache=req.use_kv_cache,
    )
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    elapsed_sec = max(time.perf_counter() - t0, 1e-9)
    latency_ms = elapsed_sec * 1000.0
    tokens_per_sec = req.max_tokens / elapsed_sec

    full_ids = out_idx[0].tolist()
    generated_text = decode(full_ids)
    completion_text = decode(full_ids[len(prompt_ids) :])

    return {
        "run_id": req.run_id,
        "prompt": req.prompt,
        "generated_text": generated_text,
        "completion_text": completion_text,
        "token_count": req.max_tokens,
        "latency_ms": round(latency_ms, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "use_kv_cache": req.use_kv_cache,
        "device": str(DEVICE),
    }


@app.post("/benchmark")
def run_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    if req.run_id:
        model, _ = _load_model_for_run(req.run_id)
        model_label = f"checkpoint:{req.run_id}"
    else:
        cfg = SupraConfig.from_preset(req.preset, vocab_size=65)
        model = SupraGPT(cfg).to(DEVICE)
        model.eval()
        model_label = f"preset:{req.preset}"

    result = benchmark_kv_cache(
        model=model,
        prompt_len=req.prompt_len,
        max_new_tokens=req.max_new_tokens,
        device=DEVICE,
        warmup_tokens=12,
    )
    return {
        **result,
        "model_label": model_label,
        "config": model.config.to_dict(),
        "num_parameters": model.num_parameters(non_embedding=False),
    }


@app.get("/corpus/status")
def corpus_status() -> Dict[str, Any]:
    return _build_corpus_status()


@app.post("/corpus/prepare")
def corpus_prepare(req: CorpusPrepareRequest) -> Dict[str, Any]:
    ingest_stats = None
    input_path = DATA_DIR / "input.txt"

    if req.ingest_from_pdf or not input_path.exists():
        if not DEFAULT_PDF.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Source PDF not found at {DEFAULT_PDF} and data/input.txt does not exist.",
            )
        ingest_stats = ingest_pdf(pdf_path=DEFAULT_PDF, output_path=input_path)

    try:
        meta = prepare_dataset(input_path=input_path, out_dir=DATA_DIR, use_bpe=req.use_bpe)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "prepared",
        "ingest_stats": ingest_stats,
        "tokenizer": meta["tokenizer"],
        "vocab_size": meta["vocab_size"],
        "train_tokens": meta["train_tokens"],
        "val_tokens": meta["val_tokens"],
        "corpus": _build_corpus_status(),
    }


# ===== From-Scratch RAG + Local Ollama Endpoints =====


class RagIngestRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=256)
    content_text: Optional[str] = Field(default=None, description="Plain text or markdown content.")
    content_base64: Optional[str] = Field(default=None, description="Base64-encoded file bytes (e.g. PDF).")
    chunk_size: int = Field(default=500, ge=100, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=400)
    embed_model: Optional[str] = Field(default="nomic-embed-text")


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    embed_model: Optional[str] = Field(default=None)


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    chat_model: str = Field(default="llama3.2", min_length=1, max_length=128)
    embed_model: Optional[str] = Field(default=None)
    top_k: int = Field(default=4, ge=1, le=12)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    history: List[Dict[str, str]] = Field(default_factory=list)


@app.get("/ollama/status")
def get_ollama_status() -> Dict[str, Any]:
    return ollama_status()


@app.get("/rag/documents")
def rag_list_documents() -> Dict[str, Any]:
    return RAG.status()


@app.post("/rag/ingest")
def rag_ingest_document(req: RagIngestRequest) -> Dict[str, Any]:
    if not req.content_text and not req.content_base64:
        raise HTTPException(status_code=400, detail="Provide either content_text or content_base64.")
    try:
        if req.content_base64:
            raw = base64.b64decode(req.content_base64)
            return RAG.ingest_bytes(
                filename=req.filename,
                raw_bytes=raw,
                chunk_size=req.chunk_size,
                chunk_overlap=req.chunk_overlap,
                embed_model=req.embed_model,
            )
        return RAG.ingest_text(
            filename=req.filename,
            text=req.content_text or "",
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            embed_model=req.embed_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.delete("/rag/documents/{doc_id}")
def rag_delete_document(doc_id: str) -> Dict[str, Any]:
    deleted = RAG.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"deleted": doc_id, "index": RAG.status()}


@app.post("/rag/search")
def rag_search(req: RagSearchRequest) -> Dict[str, Any]:
    return RAG.retrieve(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        embed_model=req.embed_model,
    )


@app.post("/rag/query")
def rag_query(req: RagQueryRequest) -> Dict[str, Any]:
    try:
        return RAG.query(
            question=req.question,
            chat_model=req.chat_model,
            embed_model=req.embed_model,
            top_k=req.top_k,
            mode=req.mode,
            temperature=req.temperature,
            history=req.history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ===== 50-Question RAG Evaluation Suite Endpoints =====


class EvalSeedRequest(BaseModel):
    chunk_size: int = Field(default=380, ge=150, le=1500)
    chunk_overlap: int = Field(default=60, ge=0, le=300)
    embed_model: Optional[str] = Field(default="nomic-embed-text")


class EvalRunRequest(BaseModel):
    top_k: int = Field(default=4, ge=1, le=12)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    limit: int = Field(default=50, ge=1, le=50)
    evaluate_generation: bool = Field(default=False)
    chat_model: str = Field(default="llama3.2", min_length=1, max_length=128)
    embed_model: Optional[str] = Field(default=None)


@app.get("/evals/dataset")
def evals_dataset() -> Dict[str, Any]:
    return EVAL_RUNNER.dataset_info()


@app.post("/evals/seed")
def evals_seed(req: EvalSeedRequest) -> Dict[str, Any]:
    return EVAL_RUNNER.seed_cs_corpus(
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
        embed_model=req.embed_model,
    )


@app.post("/evals/run")
def evals_run(req: EvalRunRequest) -> Dict[str, Any]:
    try:
        return EVAL_RUNNER.run(
            top_k=req.top_k,
            mode=req.mode,
            limit=req.limit,
            evaluate_generation=req.evaluate_generation,
            chat_model=req.chat_model,
            embed_model=req.embed_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/evals/history")
def evals_history() -> Dict[str, Any]:
    return {"runs": EVAL_RUNNER.load_history(limit=25)}


# ===== Custom MCP Server Tool Bridge =====


class McpCallRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    arguments: Dict[str, Any] = Field(default_factory=dict)


@app.get("/mcp/tools")
def mcp_list_tools() -> Dict[str, Any]:
    return {
        "server": "supra-mcp-server",
        "protocol_version": "2024-11-05",
        "stdio_command": "python -m mcp_server.server",
        "tools": MCP_REGISTRY.list_tools(),
    }


@app.post("/mcp/call")
def mcp_call_tool(req: McpCallRequest) -> Dict[str, Any]:
    try:
        output = MCP_REGISTRY.call_tool(req.name, req.arguments)
        return {"tool": req.name, "ok": True, "result": output}
    except ToolError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ===== Actionable AI Agent Endpoint =====


class AgentRunRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=4000)
    chat_model: str = Field(default="llama3.2", min_length=1, max_length=128)
    max_steps: int = Field(default=6, ge=1, le=10)
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)


@app.post("/agent/run")
def agent_run(req: AgentRunRequest) -> Dict[str, Any]:
    try:
        return AGENT.run(
            task=req.task,
            chat_model=req.chat_model,
            max_steps=req.max_steps,
            temperature=req.temperature,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
