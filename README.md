# Supra

**Supra** is a full-stack, from-scratch decoder-only mini-GPT engine in PyTorch paired with a local FastAPI inference/telemetry server and a dark-mode React + Vite developer studio.

---

## Uses of Supra

- **Learn & Experiment with LLM Internals:** Inspect and modify a clean, readable PyTorch Transformer implementation—including causal self-attention, pre-norm residual blocks, weight tying, tokenization, and KV-caching.
- **Train Custom Small Language Models Locally:** Ingest your own `.txt` or `.pdf` corpora (such as Tiny Shakespeare or custom domain text), tokenize at the character or GPT-2 BPE level, and train checkpoints on CPU or GPU.
- **Interactive Generation & Sampling Tuning:** Chat with trained checkpoints in Supra Studio's **Playground** while adjusting `temperature`, `top_k`, `max_tokens`, and toggling KV-cache live.
- **Monitor Training & Benchmark Inference:** Track train/validation loss and perplexity curves in **Telemetry**, and measure real-time KV-cache latency and throughput (`tok/s`) speedups in **Corpus & Bench**.

---

## Recent Updates

- **RAG From Scratch (`backend/rag/` + RAG Docs Tab):** Pure Python + NumPy cosine-similarity vector store and BM25 hybrid retriever (zero LangChain/LlamaIndex), PDF/TXT/MD upload, and grounded local Ollama answers with inline `[1]` citations.
- **50-Question RAG Evals (`backend/evals/` + RAG Evals Tab):** Built-in 5-domain Computer Science corpus + 50-question golden test suite scoring **Recall@k**, **MRR**, **Context Keyword Coverage**, **p50/p95 Latency**, and optional Ollama **Answer Accuracy** with persisted run history.
- **Custom MCP Server (`mcp_server/`):** Spec-compliant JSON-RPC 2.0 Model Context Protocol server over `stdio` (`python -m mcp_server.server`) exposing 8 sandboxed tools (`rag_*`, `repo_*`, `github_*`) for Supra, Claude Desktop, or Cursor.
- **Actionable AI Agent (`backend/agent/` + AI Agent Tab):** Multi-step ReAct tool-calling agent powered by local Ollama + Supra's MCP tools that reads GitHub issues, inspects repo files, runs RAG evals, and proposes concrete fixes with full step-by-step traces.
- **Ice-Blue Supra Brand Identity & Launcher:** Custom frosted-crystal diamond **S + smile** SVG logo & favicon (`frontend/public/favicon.svg`) plus one-click Windows launcher (`run.bat`).

---

## Repository Structure

```text
Supra/
├── data/
│   ├── ingest_pdf.py          # Extract & clean UTF-8 text from PDF corpora via pypdf
│   └── prepare.py             # Character-level (or optional GPT-2 BPE) tokenization -> train.bin / val.bin / meta.pkl
├── supra/
│   ├── config.py              # SupraConfig dataclass + debug & baseline presets
│   ├── attention.py           # Multi-head CausalSelfAttention with KV-cache & benchmark helper
│   ├── model.py               # Pre-Norm Transformer Block, SupraGPT, weight tying, generate()
│   └── metrics.py             # Perplexity, FLOPs/step estimator, throughput tracker
├── train.py                   # AdamW + linear warmup + cosine LR decay + grad clipping -> runs/<run_id>/
├── sample.py                  # CLI text generator & KV-cache benchmark runner
├── tests/
│   └── test_shapes_and_mask.py# Unit tests: shapes, causal invariance, step-0 ln(V) loss, 1-batch overfit, KV equivalence
├── backend/
│   └── app.py                 # FastAPI server (/health, /runs, /runs/{id}/metrics, /generate, /benchmark, /corpus/*)
├── frontend/                  # Dark-mode React + Vite + TypeScript studio (with custom ice-blue SVG logo & favicon)
├── run.bat                    # One-click Windows launcher (prepares data, starts backend + frontend, opens browser)
├── requirements.txt
└── pyproject.toml
```

---

## Architecture Overview

- **Model Core (`supra/`):**
  - **Pre-Norm Decoder Blocks:** `x = x + Attn(LN(x))` followed by `x = x + MLP(LN(x))` with GELU activation (`4 * n_embd` hidden dim) and weight-tied token embeddings (`wte.weight = lm_head.weight`).
  - **Causal Self-Attention + KV Cache:** Explicit scaled dot-product attention with lower-triangular causal masking. During autoregressive generation, `past_k` and `past_v` tensors are cached per layer so each decode step computes attention for only the newly generated token instead of re-encoding the full context.
  - **Presets:**
    - `debug`: 2 layers, 4 heads, 128 dim, block size 128 (~410K params) — fast CPU training & verification.
    - `baseline`: 6 layers, 6 heads, 384 dim, block size 256 (~10.7M params) — standard Tiny Shakespeare setup.
- **Training (`train.py`):**
  - Decoupled AdamW (weight decay on 2D+ tensors only), linear warmup + cosine LR decay, gradient L2 clipping, periodic train/val evaluation, and artifact logging to `runs/<run_id>/` (`best.pt`, `run_config.json`, `metrics.jsonl`).
- **Studio (`backend/` + `frontend/`):**
  - Local FastAPI server serving checkpoints, parsed `metrics.jsonl` series, corpus preparation, text generation with latency/throughput telemetry, and KV-cache benchmarking.
  - Dark slate React + Vite UI with **Playground**, **Training Telemetry**, and **Corpus & Bench** views.

---

## Setup

### 1. Python Environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Note on PyTorch:** If you have an NVIDIA GPU, install the CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/). On CPU-only machines, `pip install torch` works out of the box.

### 2. Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Dataset Preparation (PDF-to-TXT Note)

If your Tiny Shakespeare corpus was saved from a browser as a PDF (such as `tinyshakespeare_input.pdf`), it contains binary PDF streams and per-page browser print headers/footers (timestamps, raw GitHub URLs, and `1/580` page counters).

Convert it to a clean UTF-8 plain-text corpus first:

```bash
python data/ingest_pdf.py --pdf tinyshakespeare_input.pdf --output data/input.txt
```

Then tokenize and split 90/10 into `data/train.bin`, `data/val.bin`, and `data/meta.pkl`:

```bash
# Character-level tokenization (default, vocab_size = 65)
python data/prepare.py --input data/input.txt

# Optional GPT-2 BPE tokenization (requires tiktoken)
python data/prepare.py --input data/input.txt --bpe
```

---

## Exact Run Commands

### Run Unit Tests

```bash
pytest -v
```

### Train a Model

```bash
# Fast CPU debug run
python train.py --preset debug --max-steps 200 --batch-size 32 --eval-interval 25 --run-id debug-v1

# Full baseline run (GPU recommended)
python train.py --preset baseline --max-steps 3000 --batch-size 64 --eval-interval 100 --run-id baseline-v1
```

### Sample & Benchmark from CLI

```bash
python sample.py --ckpt runs/debug-v1/best.pt --prompt "ROMEO:`n" --max-tokens 200 --temperature 0.8 --top-k 40 --benchmark-kv
```

### One-Click Launch (Windows)

```bat
run.bat
```

Starts both the FastAPI backend (`http://127.0.0.1:8000`) and React + Vite Studio (`http://localhost:5173`) and opens your browser automatically.

### Start the FastAPI Backend (Manual)

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

### Start the React + Vite Frontend Studio

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.
