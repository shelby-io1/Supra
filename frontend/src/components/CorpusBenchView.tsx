import { useState } from "react";
import { Check, Copy, Database, FileText, Gauge, Play } from "lucide-react";
import { api } from "../api";
import type { BenchmarkResponse, CorpusStatus, RunSummary } from "../types";

interface CorpusBenchViewProps {
  corpus: CorpusStatus | null;
  runs: RunSummary[];
  selectedRunId: string;
  onCorpusUpdated: (status: CorpusStatus) => void;
}

const RESUME_SUMMARY = `Supra — From-Scratch Decoder-Only Mini-GPT Engine & Studio (PyTorch, FastAPI, React/TypeScript)
• Implemented a Pre-Norm GPT architecture from scratch in PyTorch: multi-head causal self-attention, incremental KV-cache autoregressive decoding, weight-tied embeddings, and cosine-decayed AdamW training with gradient clipping.
• Built a PDF-to-corpus ingestion pipeline (pypdf header/footer stripping + speaker-turn normalization) and binary char/BPE tokenization (train.bin, val.bin, meta.pkl) with unit tests verifying causal-mask invariance, step-0 ln(V) loss, and single-batch overfit convergence.
• Built a local FastAPI inference/telemetry server and dark-themed React + Vite developer studio featuring live text generation, KV-cache speedup benchmarking, and interactive loss/perplexity curves.`;

export function CorpusBenchView({
  corpus,
  runs,
  selectedRunId,
  onCorpusUpdated,
}: CorpusBenchViewProps) {
  const [benchRunId, setBenchRunId] = useState<string>(selectedRunId || "");
  const [promptLen, setPromptLen] = useState(32);
  const [newTokens, setNewTokens] = useState(96);
  const [benchLoading, setBenchLoading] = useState(false);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [benchResult, setBenchResult] = useState<BenchmarkResponse | null>(null);

  const [prepLoading, setPrepLoading] = useState(false);
  const [prepError, setPrepError] = useState<string | null>(null);
  const [copiedSummary, setCopiedSummary] = useState(false);

  const playableRuns = runs.filter((r) => r.has_checkpoint);

  async function handleRunBenchmark() {
    setBenchLoading(true);
    setBenchError(null);
    try {
      const res = await api.benchmark({
        run_id: benchRunId || null,
        preset: "debug",
        prompt_len: promptLen,
        max_new_tokens: newTokens,
      });
      setBenchResult(res);
    } catch (err) {
      setBenchError(err instanceof Error ? err.message : "Benchmark failed.");
    } finally {
      setBenchLoading(false);
    }
  }

  async function handlePrepareCorpus(ingestFromPdf: boolean) {
    setPrepLoading(true);
    setPrepError(null);
    try {
      const res = await api.prepareCorpus(ingestFromPdf, false);
      onCorpusUpdated(res.corpus);
    } catch (err) {
      setPrepError(err instanceof Error ? err.message : "Dataset preparation failed.");
    } finally {
      setPrepLoading(false);
    }
  }

  function handleCopySummary() {
    navigator.clipboard.writeText(RESUME_SUMMARY);
    setCopiedSummary(true);
    setTimeout(() => setCopiedSummary(false), 1800);
  }

  const maxSpeed = benchResult
    ? Math.max(benchResult.no_cache_tok_s, benchResult.kv_cache_tok_s, 1)
    : 1;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="grid-equal">
        {/* Corpus Status & PDF Ingestion */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              <Database size={16} color="#22d3ee" />
              Corpus & Tokenization Status
            </h2>
            <span className={`badge ${corpus?.ready_for_training ? "ok" : "warn"}`}>
              {corpus?.ready_for_training ? "READY" : "NOT PREPARED"}
            </span>
          </div>

          {prepError && <div className="error-banner">{prepError}</div>}

          <div className="grid-cards" style={{ marginBottom: 14 }}>
            <div className="stat-card">
              <div className="stat-label">Source PDF</div>
              <div className="stat-value">
                {corpus?.pdf_exists ? "Present" : "Missing"}
              </div>
              <div className="stat-sub">
                {corpus?.pdf_exists
                  ? `${(corpus.pdf_bytes / 1024 / 1024).toFixed(2)} MB`
                  : "tinyshakespeare_input.pdf"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">data/input.txt</div>
              <div className="stat-value">
                {corpus?.input_txt_exists ? "Clean UTF-8" : "Missing"}
              </div>
              <div className="stat-sub">
                {corpus?.input_txt_exists
                  ? `${corpus.input_txt_lines.toLocaleString()} lines`
                  : "Run ingest_pdf.py"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Vocab Size</div>
              <div className="stat-value">
                {corpus?.meta ? corpus.meta.vocab_size : "—"}
              </div>
              <div className="stat-sub">
                {corpus?.meta ? `${corpus.meta.tokenizer} (${corpus.meta.dtype})` : "—"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Train / Val Tokens</div>
              <div className="stat-value" style={{ fontSize: "0.95rem" }}>
                {corpus?.meta
                  ? `${(corpus.meta.train_tokens / 1000).toFixed(0)}k / ${(corpus.meta.val_tokens / 1000).toFixed(0)}k`
                  : "—"}
              </div>
              <div className="stat-sub">90% / 10% split</div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={prepLoading || !corpus?.pdf_exists}
              onClick={() => handlePrepareCorpus(true)}
            >
              <FileText size={14} />
              {prepLoading ? "Processing..." : "Extract PDF + Tokenize"}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={prepLoading || !corpus?.input_txt_exists}
              onClick={() => handlePrepareCorpus(false)}
            >
              Retokenize input.txt
            </button>
          </div>

          <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: 6 }}>
            CLI PDF Extraction & Preparation Commands:
          </div>
          <pre className="code-block">
{`python data/ingest_pdf.py --pdf tinyshakespeare_input.pdf --output data/input.txt
python data/prepare.py --input data/input.txt`}
          </pre>
        </section>

        {/* KV-Cache Benchmark Runner */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              <Gauge size={16} color="#34d399" />
              KV-Cache Benchmark Runner
            </h2>
            {benchResult && (
              <span className="badge ok">{benchResult.speedup.toFixed(2)}x SPEEDUP</span>
            )}
          </div>

          {benchError && <div className="error-banner">{benchError}</div>}

          <div className="field">
            <div className="field-row">
              <label htmlFor="bench-model">Target Model</label>
              <span className="field-value">
                {benchRunId ? "checkpoint" : "debug preset"}
              </span>
            </div>
            <select
              id="bench-model"
              value={benchRunId}
              onChange={(e) => setBenchRunId(e.target.value)}
            >
              <option value="">Fresh Debug Preset (2L · 4H · 128d)</option>
              {playableRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  Checkpoint: {r.run_id}
                </option>
              ))}
            </select>
          </div>

          <div className="grid-equal" style={{ gap: 12 }}>
            <div className="field">
              <div className="field-row">
                <label htmlFor="bench-prompt-len">Prompt Tokens</label>
                <span className="field-value">{promptLen}</span>
              </div>
              <input
                id="bench-prompt-len"
                type="range"
                min={8}
                max={96}
                step={8}
                value={promptLen}
                onChange={(e) => setPromptLen(parseInt(e.target.value, 10))}
              />
            </div>

            <div className="field">
              <div className="field-row">
                <label htmlFor="bench-new-tok">Decode Tokens</label>
                <span className="field-value">{newTokens}</span>
              </div>
              <input
                id="bench-new-tok"
                type="range"
                min={32}
                max={192}
                step={16}
                value={newTokens}
                onChange={(e) => setNewTokens(parseInt(e.target.value, 10))}
              />
            </div>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: "100%", marginBottom: 16 }}
            onClick={handleRunBenchmark}
            disabled={benchLoading}
          >
            <Play size={14} />
            {benchLoading ? "Benchmarking..." : "Run KV-Cache vs. No-Cache Benchmark"}
          </button>

          {benchResult ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div>
                <div className="field-row">
                  <span>Without KV Cache</span>
                  <span className="mono" style={{ color: "var(--accent-amber)" }}>
                    {benchResult.no_cache_tok_s.toFixed(1)} tok/s ({benchResult.no_cache_ms.toFixed(1)} ms)
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${(benchResult.no_cache_tok_s / maxSpeed) * 100}%`,
                      background: "var(--accent-amber)",
                    }}
                  />
                </div>
              </div>

              <div>
                <div className="field-row">
                  <span>With KV Cache</span>
                  <span className="mono" style={{ color: "var(--accent-emerald)" }}>
                    {benchResult.kv_cache_tok_s.toFixed(1)} tok/s ({benchResult.kv_cache_ms.toFixed(1)} ms)
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${(benchResult.kv_cache_tok_s / maxSpeed) * 100}%`,
                      background: "var(--accent-emerald)",
                    }}
                  />
                </div>
              </div>

              <div
                className="mono"
                style={{
                  fontSize: "0.75rem",
                  color: "var(--text-secondary)",
                  display: "flex",
                  justifyContent: "space-between",
                  paddingTop: 6,
                  borderTop: "1px solid var(--border)",
                }}
              >
                <span>model: {benchResult.model_label}</span>
                <span>device: {benchResult.device}</span>
              </div>
            </div>
          ) : (
            <div
              className="mono"
              style={{
                fontSize: "0.79rem",
                color: "var(--text-muted)",
                padding: "16px 0",
                textAlign: "center",
              }}
            >
              Run the benchmark to measure autoregressive tokens/sec with and without KV caching.
            </div>
          )}
        </section>
      </div>

      {/* Copyable Resume / README Summary Block */}
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <FileText size={16} color="#a78bfa" />
            Resume & README Summary Block
          </h2>
          <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: "5px 11px", fontSize: "0.78rem" }}
            onClick={handleCopySummary}
          >
            {copiedSummary ? <Check size={14} /> : <Copy size={14} />}
            {copiedSummary ? "Copied!" : "Copy Summary"}
          </button>
        </div>
        <pre className="code-block">{RESUME_SUMMARY}</pre>
      </section>
    </div>
  );
}
