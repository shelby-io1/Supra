# Supra

**Supra** is a local, full-stack **AI Engineering Workbench** combining a from-scratch **PyTorch mini-GPT engine** with **RAG from scratch**, a **50-question RAG evaluation suite**, a **custom Model Context Protocol (MCP) server**, and an **actionable local Ollama AI agent** inside a dark-mode React + Vite Studio.

---

## Uses of Supra

- **RAG From Scratch (No Framework Shortcuts):** Upload `.pdf`, `.txt`, `.md`, or source files, chunk them with a custom sliding-window chunker, index them with a pure NumPy cosine-similarity + BM25 hybrid retriever, and get grounded answers from local **Ollama** with inline `[1]` citations.
- **Quantitative RAG Evals (50-Question Benchmark):** Score retrieval and generation quality across 5 Computer Science domains (`DSA`, `OS`, `DBMS`, `Networks`, `AI & Supra`) using **Recall@k**, **MRR**, **Context Keyword Coverage**, **p50/p95 Latency**, and optional Ollama **Answer Accuracy** with persisted run history.
- **Custom MCP Server (`mcp_server/`):** Expose Supra's RAG, Eval, sandboxed codebase, and GitHub issue tools over JSON-RPC 2.0 `stdio` so **Supra**, **Claude Desktop**, **Cursor**, or any MCP client can invoke them directly.
- **Actionable AI Agent:** Run multi-step ReAct tool-calling workflows powered by local Ollama + MCP tools (e.g., reading GitHub issues on `shelby-io1/Supra`, inspecting repo files, running evals, and proposing concrete code fixes with live step-by-step traces).
- **Learn & Train From-Scratch Transformers (`supra/`):** Inspect, train, and benchmark a clean decoder-only GPT model in PyTorch with causal self-attention, pre-norm residual blocks, weight tying, and KV-caching (`tok/s` & latency telemetry).

---

## Repository Structure

```text
Supra/
├── backend/
│   ├── app.py                     # FastAPI server (/health, /runs, /generate, /benchmark, /corpus/*, /ollama/*, /rag/*, /evals/*, /mcp/*, /agent/*)
│   ├── ollama_client.py           # Zero-dependency HTTP client for local Ollama (/api/tags, /api/embed, /api/chat)
│   ├── rag/
│   │   ├── chunker.py             # PDF/TXT/MD text extraction & paragraph-aware sliding-window chunker
│   │   ├── store.py               # Persistent NumPy L2-normalized cosine vector store + BM25 hybrid ranker
│   │   └── pipeline.py            # End-to-end ingestion, retrieval, and grounded Ollama citation prompting
│   ├── evals/
│   │   ├── cs_eval_dataset.py     # Built-in 5-doc CS reference corpus + 50 golden evaluation questions
│   │   └── runner.py              # Automated Recall@k, MRR, keyword coverage, latency, and answer accuracy runner
│   └── agent/
│       └── runner.py              # Bounded ReAct tool-calling AI agent over Supra's MCP tool registry
├── mcp_server/
│   ├── server.py                  # Spec-compliant JSON-RPC 2.0 MCP server over stdio (python -m mcp_server.server)
│   ├── tools.py                   # 8 sandboxed MCP tools (rag_*, repo_*, github_*)
│   └── claude_desktop_config.example.json
├── supra/
│   ├── config.py                  # SupraConfig dataclass + debug & baseline presets
│   ├── attention.py               # Multi-head CausalSelfAttention with KV-cache & benchmark helper
│   ├── model.py                   # Pre-Norm Transformer Block, SupraGPT, weight tying, generate()
│   └── metrics.py                 # Perplexity, FLOPs/step estimator, throughput tracker
├── data/
│   ├── ingest_pdf.py              # Extract & clean UTF-8 text from PDF corpora via pypdf
│   └── prepare.py                 # Character-level (or optional GPT-2 BPE) tokenization -> train.bin / val.bin / meta.pkl
├── frontend/                      # Responsive dark-mode React + Vite + TypeScript Studio
│   ├── public/favicon.svg         # Custom ice-blue Supra shield favicon
│   └── src/components/            # PlaygroundView, RagView, EvalsView, McpView, AgentView, TelemetryView, CorpusBenchView
├── tests/
│   ├── test_shapes_and_mask.py    # PyTorch Transformer shapes, causal mask, step-0 loss, overfit, KV equivalence
│   ├── test_rag_scratch.py        # Chunker, NumPy cosine store, BM25, persistence & deletion tests
│   ├── test_rag_evals.py          # 50-question golden set & retrieval benchmark tests
│   ├── test_mcp_server.py         # MCP JSON-RPC protocol, tools/list, tools/call & path-sandbox tests
│   └── test_agent.py              # Multi-step ReAct agent tool loop tests
├── train.py                       # AdamW + linear warmup + cosine LR decay + grad clipping -> runs/<run_id>/
├── sample.py                      # CLI text generator & KV-cache benchmark runner
├── run.bat                        # One-click Windows launcher (prepares data, starts backend + frontend, opens browser)
├── requirements.txt
└── pyproject.toml
```

---

## Architecture Overview

- **From-Scratch RAG + Ollama (`backend/rag/` + `backend/ollama_client.py`):**
  - Custom sliding-window chunking, L2-normalized NumPy dot-product cosine similarity (`embeddings.npy`), and pure-Python BM25 lexical scoring fused into **Hybrid Retrieval** (no LangChain, LlamaIndex, or external vector DB).
- **50-Question RAG Evals (`backend/evals/`):**
  - Evaluates `hybrid`, `dense`, and `bm25` retrieval across 50 CS questions, logging `Recall@k`, `MRR`, `Context Keyword Recall`, `p50/p95 ms`, and optional Ollama `Answer Accuracy` + `Citation Rate` to `data/rag_evals/history.jsonl`.
- **Custom MCP Server (`mcp_server/`):**
  - Implements MCP `2024-11-05` (`initialize`, `ping`, `tools/list`, `tools/call`) exposing `rag_list_documents`, `rag_search`, `rag_run_eval`, `repo_list_files`, `repo_read_file`, `repo_search_code`, `github_list_issues`, and `github_get_issue`.
- **Actionable AI Agent (`backend/agent/`):**
  - Runs a bounded ReAct loop powered by local Ollama, invoking MCP tools step-by-step and returning a full execution trace (`Thought -> Tool Call -> Observation -> Final Answer`).
- **PyTorch Mini-GPT Core (`supra/` + `train.py`):**
  - Pre-Norm decoder blocks (`x = x + Attn(LN(x))`, `x = x + MLP(LN(x))`), GELU activation, weight-tied embeddings, and per-layer KV-caching.
  - Presets: `debug` (~410K params for fast CPU runs) and `baseline` (~10.7M params for GPU runs).
- **Supra Studio (`frontend/`):**
  - Dark-mode React + Vite UI with **New chat (Playground)**, **RAG Docs**, **RAG Evals**, **AI Agent**, **Telemetry**, and **Corpus & Bench** views.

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

### 3. Local Ollama (For RAG Answers, Generation Evals & AI Agent)

Install [Ollama](https://ollama.com/) and pull a local chat model + embedding model:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

*(Optional)* Set `GITHUB_TOKEN` in your environment if you want higher GitHub API rate limits for `github_list_issues` / `github_get_issue`.

---

## Exact Run Commands

### Run All Unit Tests (12 Tests)

```bash
python -m pytest -v
```

### One-Click Launch (Windows)

```bat
run.bat
```

Starts both the FastAPI backend (`http://127.0.0.1:8000`) and React + Vite Studio (`http://localhost:5173`) and opens your browser automatically.

### Start Backend & Frontend Manually

```bash
# Terminal 1 — FastAPI backend
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite Studio
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

### Run the Custom MCP Server (`stdio`)

```bash
python -m mcp_server.server
```

To connect Supra's MCP server to **Claude Desktop** or **Cursor**, copy the config from `mcp_server/claude_desktop_config.example.json`.

### Dataset Prep, Training & CLI Sampling (PyTorch Mini-GPT)

```bash
# Prepare Tiny Shakespeare corpus
python data/ingest_pdf.py --pdf tinyshakespeare_input.pdf --output data/input.txt
python data/prepare.py --input data/input.txt          # char-level (add --bpe for GPT-2 BPE)

# Train a checkpoint
python train.py --preset debug --max-steps 200 --batch-size 32 --eval-interval 25 --run-id debug-v1

# Sample & benchmark KV-cache from CLI
python sample.py --ckpt runs/debug-v1/best.pt --prompt "ROMEO:`n" --max-tokens 200 --temperature 0.8 --top-k 40 --benchmark-kv
```

---

## Verified End-to-End Test Results

### Backend & Unit Tests (`python -m pytest -v`)
- **12/12 unit tests passing** across PyTorch Transformer shapes/causal mask/KV-cache equivalence, from-scratch RAG chunker/NumPy cosine/BM25 store, 50-question RAG evaluation suite, JSON-RPC 2.0 MCP server + path sandboxing, and multi-step ReAct AI Agent.
- **17/17 FastAPI endpoints verified HTTP 200** (`/health`, `/runs`, `/runs/{id}/metrics`, `/generate`, `/benchmark`, `/corpus/status`, `/ollama/status`, `/rag/*`, `/evals/*`, `/mcp/*`).

### Live Browser End-to-End UI Tests (`http://localhost:5173`) — 7/7 PASS

| Area | Status | Verified Behavior & Metrics |
| :--- | :---: | :--- |
| **Playground (New chat)** | PASS | Live backend connection, ice-blue Supra shield logo, clean section tabs (`RAG Docs`, `RAG Evals`, `MCP Server`, `AI Agent`), `ROMEO:` generation at `185.6 tok/s` (`970 ms`), Tuning sliders & KV-cache toggle. |
| **RAG Docs** | PASS | Pasted & indexed document (`1 doc · 1 chunk`), verified document listing, and deleted cleanly back to `0 docs`. |
| **RAG Evals (50-Q)** | PASS | Seeded 5 CS docs (`40 chunks`) and ran all 50 questions in `0.05s`: **Recall@4 `100.0%`**, **MRR `0.990`**, **Context Coverage `100.0%`**, **Latency `0.7 ms` (`p95 1.1 ms`)**. |
| **MCP Server** | PASS | Listed all `8 Tools Registered` + Claude Desktop JSON config; executed `repo_list_files` live (`33 ms` JSON response). |
| **AI Agent** | PASS | Rendered 8 MCP tools inspector, 4 task presets, task input, and Ollama status indicator. |
| **Telemetry & Corpus/Bench** | PASS | Rendered `debug-v1` loss/perplexity charts (`418.6K` params, val loss `2.4519`, ppl `11.61`), corpus status (`40,457` lines), and **`1.81x` KV-cache speedup** (`101.3` → `183.7 tok/s`). |
| **Mobile Responsive (`390×844`)** | PASS | Zero horizontal overflow, compact top tabs (`RAG`, `Evals`, `MCP`, `Agent`), slide-over hamburger sidebar drawer (`276px`), and auto-close on navigation. |
