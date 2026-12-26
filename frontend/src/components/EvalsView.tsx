import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  ClipboardCheck,
  Database,
  Play,
  RefreshCw,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type {
  EvalDatasetInfo,
  EvalRunResponse,
  EvalRunSummary,
  OllamaStatus,
} from "../types";

function pct(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

export function EvalsView() {
  const [dataset, setDataset] = useState<EvalDatasetInfo | null>(null);
  const [history, setHistory] = useState<EvalRunSummary[]>([]);
  const [ollama, setOllama] = useState<OllamaStatus | null>(null);
  const [latest, setLatest] = useState<EvalRunResponse | null>(null);

  const [mode, setMode] = useState<"hybrid" | "dense" | "bm25">("hybrid");
  const [topK, setTopK] = useState(4);
  const [limit, setLimit] = useState(50);
  const [evalGen, setEvalGen] = useState(false);
  const [chatModel, setChatModel] = useState("llama3.2");
  const [filter, setFilter] = useState<"all" | "pass" | "fail">("all");

  const [busySeed, setBusySeed] = useState(false);
  const [busyRun, setBusyRun] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [ds, hist, ol] = await Promise.all([
        api.evalsDataset(),
        api.evalsHistory(),
        api.ollamaStatus(),
      ]);
      setDataset(ds);
      setHistory(hist.runs);
      setOllama(ol);
      if (ol.online && ol.models.length > 0) {
        const nonEmbed = ol.models.filter((m) => !m.toLowerCase().includes("embed"));
        if (nonEmbed.length > 0) setChatModel(nonEmbed[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evals state.");
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  async function handleSeed() {
    setBusySeed(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.evalsSeed({ chunk_size: 380, chunk_overlap: 60 });
      setNotice(
        res.warnings.length > 0
          ? `Seeded ${res.seeded_count} CS docs (${res.index.chunk_count} chunks). ${res.warnings[0]}`
          : `Seeded ${res.seeded_count} CS docs (${res.index.chunk_count} chunks) into the RAG index.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to seed CS corpus.");
    } finally {
      setBusySeed(false);
    }
  }

  async function handleRunEval() {
    setBusyRun(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.evalsRun({
        top_k: topK,
        mode,
        limit,
        evaluate_generation: evalGen,
        chat_model: chatModel,
      });
      setLatest(res);
      const hist = await api.evalsHistory();
      setHistory(hist.runs);
      setNotice(
        `Completed ${res.summary.num_questions}-question eval in ${res.summary.elapsed_sec}s ` +
          `(Recall@${res.summary.top_k}: ${pct(res.summary.recall_at_k)}, MRR: ${res.summary.mrr.toFixed(3)}).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation run failed.");
    } finally {
      setBusyRun(false);
    }
  }

  const activeSummary = latest?.summary ?? history[0] ?? null;
  const filteredResults = (latest?.results ?? []).filter((r) => {
    if (filter === "pass") return r.hit;
    if (filter === "fail") return !r.hit;
    return true;
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <ClipboardCheck size={19} color="#34d399" />
          <h2 style={{ margin: 0, fontSize: "1.12rem", fontWeight: 600 }}>
            RAG Evaluations · {dataset?.total_questions ?? 50}-Question Benchmark
          </h2>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            className="pill-btn-dark"
            disabled={busySeed}
            onClick={handleSeed}
          >
            <Database size={14} />
            <span>{busySeed ? "Seeding..." : "Seed 5 CS Docs"}</span>
          </button>

          <button
            type="button"
            className="pill-btn-upgrade"
            disabled={busyRun}
            onClick={handleRunEval}
          >
            <Play size={14} />
            <span>{busyRun ? `Running ${limit} Qs...` : `Run ${limit}-Q Eval`}</span>
          </button>

          <button type="button" className="chip" onClick={loadAll}>
            <RefreshCw size={12} style={{ verticalAlign: "middle" }} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {notice && (
        <div
          style={{
            padding: "10px 14px",
            borderRadius: 10,
            background: "rgba(52, 211, 153, 0.1)",
            border: "1px solid rgba(52, 211, 153, 0.3)",
            color: "#a7f3d0",
            fontSize: "0.84rem",
          }}
        >
          {notice}
        </div>
      )}

      {/* Controls Card */}
      <div
        style={{
          background: "var(--bg-surface)",
          border: "1px solid var(--border)",
          borderRadius: 14,
          padding: 16,
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
          gap: 12,
          alignItems: "end",
        }}
      >
        <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
          Retrieval Mode
          <select
            className="composer-select"
            value={mode}
            onChange={(e) => setMode(e.target.value as "hybrid" | "dense" | "bm25")}
            style={{ width: "100%", padding: "6px 10px" }}
          >
            <option value="hybrid">Hybrid (Cosine + BM25)</option>
            <option value="dense">Dense Cosine Only</option>
            <option value="bm25">BM25 Lexical Only</option>
          </select>
        </label>

        <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
          Top-K: {topK}
          <input
            type="range"
            min={1}
            max={10}
            value={topK}
            onChange={(e) => setTopK(parseInt(e.target.value, 10))}
          />
        </label>

        <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
          Questions to Score
          <select
            className="composer-select"
            value={limit}
            onChange={(e) => setLimit(parseInt(e.target.value, 10))}
            style={{ width: "100%", padding: "6px 10px" }}
          >
            <option value={50}>All 50 Questions</option>
            <option value={25}>25 Questions</option>
            <option value={10}>10 Questions (Quick)</option>
          </select>
        </label>

        <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
          Ollama Answer Eval
          <div style={{ display: "flex", alignItems: "center", gap: 8, paddingTop: 4 }}>
            <button
              type="button"
              className={`toggle-btn ${evalGen ? "on" : ""}`}
              onClick={() => setEvalGen((v) => !v)}
              aria-label="Toggle Ollama Generation Eval"
            >
              <span className="toggle-knob" />
            </button>
            <span style={{ fontSize: "0.78rem", color: evalGen ? "#34d399" : "var(--text-muted)" }}>
              {evalGen ? (ollama?.online ? chatModel : "Needs Ollama") : "Retrieval only (fast)"}
            </span>
          </div>
        </label>
      </div>

      {/* KPI Cards */}
      {activeSummary && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
            gap: 12,
          }}
        >
          {[
            {
              label: `Recall@${activeSummary.top_k}`,
              value: pct(activeSummary.recall_at_k),
              sub: `${activeSummary.effective_mode} · ${activeSummary.num_questions} Qs`,
              color: "#34d399",
            },
            {
              label: "MRR",
              value: activeSummary.mrr.toFixed(3),
              sub: "Mean Reciprocal Rank",
              color: "#38bdf8",
            },
            {
              label: "Context Coverage",
              value: pct(activeSummary.context_keyword_recall),
              sub: "Expected facts in top-K",
              color: "#a78bfa",
            },
            {
              label: "Retrieval Latency",
              value: `${activeSummary.p50_retrieval_ms.toFixed(1)} ms`,
              sub: `p95: ${activeSummary.p95_retrieval_ms.toFixed(1)} ms`,
              color: "#fbbf24",
            },
            ...(activeSummary.evaluate_generation
              ? [
                  {
                    label: "Answer Accuracy",
                    value: pct(activeSummary.answer_accuracy),
                    sub: `Citations: ${pct(activeSummary.citation_rate)}`,
                    color: "#34d399",
                  },
                ]
              : []),
          ].map((kpi) => (
            <div
              key={kpi.label}
              style={{
                background: "var(--bg-surface)",
                border: "1px solid var(--border)",
                borderRadius: 12,
                padding: "14px 16px",
              }}
            >
              <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>
                {kpi.label}
              </div>
              <div
                className="mono"
                style={{ fontSize: "1.45rem", fontWeight: 700, color: kpi.color, margin: "4px 0" }}
              >
                {kpi.value}
              </div>
              <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{kpi.sub}</div>
            </div>
          ))}
        </div>
      )}

      {/* Category Breakdown */}
      {activeSummary && (
        <div
          style={{
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
            borderRadius: 14,
            padding: 16,
          }}
        >
          <div style={{ fontWeight: 600, fontSize: "0.9rem", marginBottom: 12 }}>
            Accuracy by CS Category ({activeSummary.eval_id})
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {Object.entries(activeSummary.by_category).map(([cat, m]) => (
              <div key={cat} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: "0.8rem",
                  }}
                >
                  <span>
                    {cat}{" "}
                    <span style={{ color: "var(--text-muted)" }}>({m.total} Qs)</span>
                  </span>
                  <span className="mono" style={{ fontSize: "0.76rem", color: "#38bdf8" }}>
                    Recall {pct(m.recall_at_k)} · MRR {m.mrr.toFixed(2)} · FactCov{" "}
                    {pct(m.context_keyword_recall)}
                  </span>
                </div>
                <div
                  style={{
                    height: 7,
                    borderRadius: 999,
                    background: "var(--bg-input)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.round(m.recall_at_k * 100)}%`,
                      height: "100%",
                      background: "linear-gradient(90deg, #38bdf8, #34d399)",
                      borderRadius: 999,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Per-Question Breakdown (from latest run) */}
      {latest && (
        <div
          style={{
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
            borderRadius: 14,
            padding: 16,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 12,
              flexWrap: "wrap",
              gap: 8,
            }}
          >
            <div style={{ fontWeight: 600, fontSize: "0.9rem" }}>
              Per-Question Results ({filteredResults.length}/{latest.results.length})
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {(["all", "pass", "fail"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  className="chip"
                  style={{
                    borderColor: filter === f ? "#38bdf8" : undefined,
                    color: filter === f ? "#e0f2fe" : undefined,
                  }}
                  onClick={() => setFilter(f)}
                >
                  {f.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 360, overflowY: "auto" }}>
            {filteredResults.map((r) => (
              <div
                key={r.id}
                style={{
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  fontSize: "0.8rem",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: 10 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                    {r.hit ? (
                      <CheckCircle2 size={14} color="#34d399" />
                    ) : (
                      <XCircle size={14} color="#fb7185" />
                    )}
                    <span className="mono" style={{ color: "var(--text-muted)", fontSize: "0.74rem" }}>
                      {r.id}
                    </span>
                    <span style={{ fontWeight: 500 }}>{r.question}</span>
                  </div>
                  <span className="mono" style={{ fontSize: "0.72rem", color: "#38bdf8", flexShrink: 0 }}>
                    {r.matched_rank ? `rank #${r.matched_rank}` : "miss"} · cov{" "}
                    {pct(r.context_keyword_recall)}
                  </span>
                </div>
                {r.answer && (
                  <div style={{ color: "var(--text-secondary)", fontSize: "0.77rem", paddingLeft: 21 }}>
                    <strong>Ollama ({pct(r.answer_accuracy)}):</strong> {r.answer}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Eval History Table */}
      {history.length > 0 && (
        <div
          style={{
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
            borderRadius: 14,
            padding: 16,
            overflowX: "auto",
          }}
        >
          <div style={{ fontWeight: 600, fontSize: "0.9rem", marginBottom: 10 }}>
            Benchmark History ({history.length} runs)
          </div>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
            <thead>
              <tr style={{ color: "var(--text-muted)", textAlign: "left", borderBottom: "1px solid var(--border)" }}>
                <th style={{ padding: "6px 8px" }}>Run</th>
                <th style={{ padding: "6px 8px" }}>Mode</th>
                <th style={{ padding: "6px 8px" }}>Qs / K</th>
                <th style={{ padding: "6px 8px" }}>Recall@K</th>
                <th style={{ padding: "6px 8px" }}>MRR</th>
                <th style={{ padding: "6px 8px" }}>Fact Cov</th>
                <th style={{ padding: "6px 8px" }}>p50 ms</th>
              </tr>
            </thead>
            <tbody>
              {history.map((h) => (
                <tr key={h.eval_id} style={{ borderBottom: "1px solid rgba(255,255,255,0.04)" }}>
                  <td className="mono" style={{ padding: "7px 8px" }}>{h.eval_id}</td>
                  <td style={{ padding: "7px 8px" }}>{h.effective_mode}</td>
                  <td className="mono" style={{ padding: "7px 8px" }}>{h.num_questions} / {h.top_k}</td>
                  <td className="mono" style={{ padding: "7px 8px", color: "#34d399" }}>{pct(h.recall_at_k)}</td>
                  <td className="mono" style={{ padding: "7px 8px", color: "#38bdf8" }}>{h.mrr.toFixed(3)}</td>
                  <td className="mono" style={{ padding: "7px 8px" }}>{pct(h.context_keyword_recall)}</td>
                  <td className="mono" style={{ padding: "7px 8px" }}>{h.p50_retrieval_ms.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
