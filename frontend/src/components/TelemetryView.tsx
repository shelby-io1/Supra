import { useEffect, useState } from "react";
import { Activity, Layers } from "lucide-react";
import { api } from "../api";
import type { MetricPoint, RunMetricsResponse, RunSummary } from "../types";

interface TelemetryViewProps {
  runs: RunSummary[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
}

interface DualChartProps {
  title: string;
  points: MetricPoint[];
  trainKey: "train_loss" | "train_ppl";
  valKey: "val_loss" | "val_ppl";
  unitLabel: string;
}

function DualLineChart({
  title,
  points,
  trainKey,
  valKey,
  unitLabel,
}: DualChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (points.length === 0) {
    return (
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">{title}</h3>
        </div>
        <div
          style={{
            height: 220,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "var(--text-muted)",
            fontFamily: "var(--font-mono)",
            fontSize: "0.82rem",
          }}
        >
          No metric points logged yet.
        </div>
      </div>
    );
  }

  const width = 560;
  const height = 230;
  const pad = { top: 18, right: 18, bottom: 32, left: 48 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const minStep = points[0].step;
  const maxStep = Math.max(points[points.length - 1].step, minStep + 1);

  const allVals = points.flatMap((p) => [p[trainKey], p[valKey]]);
  const minValRaw = Math.min(...allVals);
  const maxValRaw = Math.max(...allVals);
  const span = Math.max(maxValRaw - minValRaw, 1e-4);
  const minVal = Math.max(0, minValRaw - span * 0.08);
  const maxVal = maxValRaw + span * 0.08;

  const xScale = (step: number) =>
    pad.left + ((step - minStep) / (maxStep - minStep)) * innerW;
  const yScale = (val: number) =>
    pad.top + innerH - ((val - minVal) / (maxVal - minVal)) * innerH;

  const trainPath = points
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(p.step).toFixed(1)} ${yScale(p[trainKey]).toFixed(1)}`)
    .join(" ");
  const valPath = points
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(p.step).toFixed(1)} ${yScale(p[valKey]).toFixed(1)}`)
    .join(" ");

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minVal + t * (maxVal - minVal));
  const hovered = hoverIdx !== null ? points[hoverIdx] : points[points.length - 1];

  return (
    <div className="panel">
      <div className="panel-header">
        <h3 className="panel-title">{title}</h3>
        <div className="status-strip">
          <span className="badge cyan">
            TRAIN: {hovered[trainKey].toFixed(3)}
          </span>
          <span className="badge ok">
            VAL: {hovered[valKey].toFixed(3)}
          </span>
          <span className="badge">STEP {hovered.step}</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal Gridlines & Y labels */}
        {yTicks.map((tick, idx) => {
          const y = yScale(tick);
          return (
            <g key={idx}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="#1e293b"
                strokeDasharray="3 3"
              />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                fill="#64748b"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {tick >= 100 ? tick.toFixed(0) : tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* X axis step labels */}
        {[minStep, Math.round((minStep + maxStep) / 2), maxStep].map((s, i) => (
          <text
            key={i}
            x={xScale(s)}
            y={height - 8}
            textAnchor="middle"
            fill="#64748b"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            step {s}
          </text>
        ))}

        {/* Lines */}
        <path d={trainPath} fill="none" stroke="#22d3ee" strokeWidth="2.2" />
        <path d={valPath} fill="none" stroke="#34d399" strokeWidth="2.2" />

        {/* Points + interactive hover hit targets */}
        {points.map((p, idx) => {
          const cx = xScale(p.step);
          const cyTrain = yScale(p[trainKey]);
          const cyVal = yScale(p[valKey]);
          const active = hoverIdx === idx;
          return (
            <g key={p.step}>
              {active && (
                <line
                  x1={cx}
                  y1={pad.top}
                  x2={cx}
                  y2={height - pad.bottom}
                  stroke="#334155"
                  strokeWidth="1"
                />
              )}
              <circle
                cx={cx}
                cy={cyTrain}
                r={active ? 4.5 : 2.5}
                fill="#22d3ee"
              />
              <circle
                cx={cx}
                cy={cyVal}
                r={active ? 4.5 : 2.5}
                fill="#34d399"
              />
              <rect
                x={cx - Math.max(innerW / Math.max(points.length, 1) / 2, 10)}
                y={pad.top}
                width={Math.max(innerW / Math.max(points.length, 1), 20)}
                height={innerH}
                fill="transparent"
                onMouseEnter={() => setHoverIdx(idx)}
              />
            </g>
          );
        })}
      </svg>

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: "0.73rem",
          color: "var(--text-muted)",
          marginTop: 6,
          fontFamily: "var(--font-mono)",
        }}
      >
        <span>metric: {unitLabel}</span>
        <span>{points.length} eval checkpoints</span>
      </div>
    </div>
  );
}

function formatParams(n?: number): string {
  if (!n) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

export function TelemetryView({
  runs,
  selectedRunId,
  onSelectRun,
}: TelemetryViewProps) {
  const [data, setData] = useState<RunMetricsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedRunId && runs.length > 0) {
      onSelectRun(runs[0].run_id);
    }
  }, [runs, selectedRunId, onSelectRun]);

  useEffect(() => {
    if (!selectedRunId) {
      setData(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getRunMetrics(selectedRunId)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load metrics.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRunId]);

  const summary = data?.summary ?? runs.find((r) => r.run_id === selectedRunId);
  const cfg = summary?.config;
  const points = data?.points ?? [];

  return (
    <div>
      {/* Run Selector Bar */}
      <div className="panel" style={{ marginBottom: 18 }}>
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
            <Activity size={17} color="#22d3ee" />
            <strong>Training Run Telemetry</strong>
          </div>
          <div style={{ minWidth: 260 }}>
            <select
              value={selectedRunId}
              onChange={(e) => onSelectRun(e.target.value)}
              disabled={runs.length === 0}
            >
              {runs.length === 0 ? (
                <option value="">No runs found in runs/</option>
              ) : (
                runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({r.preset || "custom"})
                  </option>
                ))
              )}
            </select>
          </div>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {/* Config Cards */}
      <div className="grid-cards">
        <div className="stat-card">
          <div className="stat-label">Parameters</div>
          <div className="stat-value">{formatParams(summary?.num_parameters)}</div>
          <div className="stat-sub">
            {summary?.num_parameters ? `${summary.num_parameters.toLocaleString()} total` : "—"}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Architecture</div>
          <div className="stat-value">
            {cfg ? `${cfg.n_layer}L · ${cfg.n_head}H` : "—"}
          </div>
          <div className="stat-sub">
            {cfg ? `d_model=${cfg.n_embd} · T=${cfg.block_size}` : "—"}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Vocabulary</div>
          <div className="stat-value">{cfg ? cfg.vocab_size : "—"}</div>
          <div className="stat-sub">{summary?.tokenizer || "char"} tokenizer</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Best Val Loss</div>
          <div className="stat-value" style={{ color: "var(--accent-emerald)" }}>
            {summary?.best_val_loss !== undefined
              ? summary.best_val_loss.toFixed(4)
              : "—"}
          </div>
          <div className="stat-sub">
            ppl{" "}
            {summary?.best_val_ppl !== undefined
              ? summary.best_val_ppl.toFixed(2)
              : "—"}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">FLOPs / Step</div>
          <div className="stat-value">
            {summary?.flops_per_step
              ? `${(summary.flops_per_step / 1e9).toFixed(2)}G`
              : "—"}
          </div>
          <div className="stat-sub">device: {summary?.device || "—"}</div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid-equal" style={{ marginBottom: 18 }}>
        <DualLineChart
          title="Train & Val Cross-Entropy Loss"
          points={points}
          trainKey="train_loss"
          valKey="val_loss"
          unitLabel="nats / token"
        />
        <DualLineChart
          title="Train & Val Perplexity (exp(loss))"
          points={points}
          trainKey="train_ppl"
          valKey="val_ppl"
          unitLabel="perplexity"
        />
      </div>

      {/* Evaluation Log Table */}
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">
            <Layers size={15} color="#a78bfa" />
            Evaluation History (`metrics.jsonl`)
          </h3>
          {loading && <span className="badge">LOADING...</span>}
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Train Loss</th>
                <th>Val Loss</th>
                <th>Train PPL</th>
                <th>Val PPL</th>
                <th>LR</th>
                <th>Tok/s</th>
                <th>ms/step</th>
              </tr>
            </thead>
            <tbody>
              {points.length === 0 ? (
                <tr>
                  <td colSpan={8} style={{ color: "var(--text-muted)", textAlign: "center" }}>
                    No evaluation logs available for this run.
                  </td>
                </tr>
              ) : (
                [...points].reverse().slice(0, 12).map((pt) => (
                  <tr key={pt.step}>
                    <td>{pt.step}</td>
                    <td>{pt.train_loss.toFixed(4)}</td>
                    <td style={{ color: "var(--accent-emerald)" }}>
                      {pt.val_loss.toFixed(4)}
                    </td>
                    <td>{pt.train_ppl.toFixed(2)}</td>
                    <td>{pt.val_ppl.toFixed(2)}</td>
                    <td>{pt.lr.toExponential(2)}</td>
                    <td>{pt.tokens_per_sec.toFixed(1)}</td>
                    <td>{pt.ms_per_step.toFixed(1)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
