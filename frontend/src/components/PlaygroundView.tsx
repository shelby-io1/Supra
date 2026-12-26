import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUp,
  Check,
  Copy,
  Cpu,
  Database,
  Gauge,
  Plus,
  Sparkles,
  Terminal,
  Zap,
} from "lucide-react";
import { api } from "../api";
import type { GenerateResponse, RunSummary } from "../types";
import { SupraSparkIcon } from "./Sidebar";

const PRESET_PROMPTS = [
  { label: "ROMEO:", value: "ROMEO:\n" },
  { label: "JULIET:", value: "JULIET:\n" },
  { label: "First Citizen:", value: "First Citizen:\n" },
  { label: "KING RICHARD III:", value: "KING RICHARD III:\n" },
  { label: "MENENIUS:", value: "MENENIUS:\n" },
];

export interface ChatTurn {
  id: string;
  prompt: string;
  response: GenerateResponse;
}

interface PlaygroundViewProps {
  runs: RunSummary[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
  turns: ChatTurn[];
  onAppendTurn: (turn: ChatTurn) => void;
  showTuning: boolean;
  onToggleTuning: () => void;
  onGoToCorpus: () => void;
  onGoToTelemetry: () => void;
}

export function PlaygroundView({
  runs,
  selectedRunId,
  onSelectRun,
  turns,
  onAppendTurn,
  showTuning,
  onToggleTuning,
  onGoToCorpus,
  onGoToTelemetry,
}: PlaygroundViewProps) {
  const playableRuns = runs.filter((r) => r.has_checkpoint);

  const [prompt, setPrompt] = useState("");
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(40);
  const [maxTokens, setMaxTokens] = useState(180);
  const [useKvCache, setUseKvCache] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!selectedRunId && playableRuns.length > 0) {
      onSelectRun(playableRuns[0].run_id);
    }
  }, [playableRuns, selectedRunId, onSelectRun]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns, loading]);

  async function handleGenerate(overridePrompt?: string) {
    const text = (overridePrompt ?? prompt).trim() ? (overridePrompt ?? prompt) : "ROMEO:\n";
    if (!selectedRunId) {
      setError(
        "No trained checkpoint found. Train a debug checkpoint with `python train.py --preset debug --max-steps 200 --run-id debug-v1`."
      );
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.generate({
        run_id: selectedRunId,
        prompt: text,
        max_tokens: maxTokens,
        temperature,
        top_k: topK,
        use_kv_cache: useKvCache,
      });
      onAppendTurn({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        prompt: text,
        response: res,
      });
      setPrompt("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Generation failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!loading) handleGenerate();
    }
  }

  function handleCopy(id: string, text: string) {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1600);
  }

  const activeRun = playableRuns.find((r) => r.run_id === selectedRunId);

  const composerElement = (
    <div className="composer-container">
      {error && <div className="error-banner">{error}</div>}

      <div className="composer-pill">
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTuning}
          title="Presets & Sampling Controls"
        >
          <Plus size={19} />
        </button>

        <input
          type="text"
          className="composer-input"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask Supra..."
          disabled={loading}
        />

        <select
          className="composer-select"
          value={selectedRunId}
          onChange={(e) => onSelectRun(e.target.value)}
          title="Select checkpoint"
        >
          {playableRuns.length === 0 ? (
            <option value="">No ckpt</option>
          ) : (
            playableRuns.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id}
              </option>
            ))
          )}
        </select>

        <button
          type="button"
          className={`send-circle ${prompt.trim() || selectedRunId ? "ready" : ""}`}
          onClick={() => handleGenerate()}
          disabled={loading || !selectedRunId}
          title="Generate continuation"
        >
          <ArrowUp size={17} />
        </button>
      </div>

      {/* Mode Switcher below prompt pill (mirrors Gemini's Chat | Task pill) */}
      <div style={{ display: "flex", justifyContent: "center" }}>
        <div className="mode-switcher">
          <button
            type="button"
            className={`mode-pill ${!showTuning ? "active" : ""}`}
            onClick={() => {
              if (showTuning) onToggleTuning();
            }}
          >
            Chat
          </button>
          <button
            type="button"
            className={`mode-pill ${showTuning ? "active" : ""}`}
            onClick={() => {
              if (!showTuning) onToggleTuning();
            }}
          >
            Tuning
          </button>
        </div>
      </div>

      {/* Expandable Presets + Sliders Panel */}
      {showTuning && (
        <div className="tuning-popover">
          <div className="tuning-grid">
            <div>
              <div className="field-row">
                <label>Temperature</label>
                <span className="field-value">
                  {temperature === 0 ? "0.00 (greedy)" : temperature.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
              />
            </div>

            <div>
              <div className="field-row">
                <label>Top-K</label>
                <span className="field-value">
                  {topK === 0 ? "off" : topK}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={1}
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value, 10))}
              />
            </div>

            <div>
              <div className="field-row">
                <label>Max Tokens</label>
                <span className="field-value">{maxTokens}</span>
              </div>
              <input
                type="range"
                min={16}
                max={512}
                step={16}
                value={maxTokens}
                onChange={(e) => setMaxTokens(parseInt(e.target.value, 10))}
              />
            </div>
          </div>

          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              paddingTop: 10,
              borderTop: "1px solid var(--border)",
            }}
          >
            <div className="preset-row">
              {PRESET_PROMPTS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  className="chip"
                  onClick={() => setPrompt(p.value)}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                KV Cache
              </span>
              <button
                type="button"
                className={`toggle-btn ${useKvCache ? "on" : ""}`}
                onClick={() => setUseKvCache((v) => !v)}
                aria-label="Toggle KV Cache"
              >
                <span className="toggle-knob" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );

  // Empty state -> Gemini centered hero
  if (turns.length === 0) {
    return (
      <div className="playground-wrap">
        <div className="hero-center">
          {/* Capability icons row (matching Gemini's Google app icon strip) */}
          <div className="capability-icons">
            <span className="cap-badge" title="PyTorch Mini-GPT Core">
              <Cpu size={15} color="#fb7185" />
            </span>
            <span className="cap-badge" title="KV-Cache Fast Decoding">
              <Zap size={15} color="#fbbf24" />
            </span>
            <span className="cap-badge" title="Tiny Shakespeare Corpus">
              <Database size={15} color="#38bdf8" />
            </span>
            <span className="cap-badge" title="Loss & Perplexity Telemetry">
              <Activity size={15} color="#34d399" />
            </span>
            <span className="cap-badge" title="KV-Cache Benchmark">
              <Gauge size={15} color="#a78bfa" />
            </span>
            <span className="cap-badge" title="Local Studio CLI">
              <Terminal size={15} color="#60a5fa" />
            </span>
          </div>

          <h1 className="hero-title">Hi, welcome to Supra</h1>

          <button
            type="button"
            className="setup-chip"
            onClick={activeRun ? onGoToTelemetry : onGoToCorpus}
          >
            <Sparkles size={13} color="#60a5fa" />
            {activeRun
              ? `Checkpoint: ${activeRun.run_id}${
                  activeRun.best_val_loss !== undefined
                    ? ` · val ${activeRun.best_val_loss.toFixed(3)}`
                    : ""
                }`
              : "Finish setup · Train or inspect corpus"}
          </button>

          {composerElement}
        </div>
      </div>
    );
  }

  // Active thread state -> Scrollable messages + bottom-docked pill
  return (
    <div className="playground-wrap">
      <div className="chat-scroll">
        <div className="chat-thread">
          {turns.map((t) => (
            <div key={t.id} style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="msg-user">{t.prompt}</div>

              <div className="msg-assistant">
                <div style={{ paddingTop: 4 }}>
                  <SupraSparkIcon size={20} />
                </div>
                <div className="msg-body">
                  <div className="msg-content">
                    <span style={{ color: "var(--accent-cyan)", fontWeight: 600 }}>
                      {t.response.prompt}
                    </span>
                    <span>{t.response.completion_text}</span>
                  </div>
                  <div className="msg-telemetry">
                    <span className="badge ok">
                      {t.response.tokens_per_sec.toFixed(1)} tok/s
                    </span>
                    <span className="badge cyan">
                      {t.response.latency_ms.toFixed(1)} ms
                    </span>
                    <span className="badge">
                      {t.response.use_kv_cache ? "KV ON" : "KV OFF"}
                    </span>
                    <span className="badge">{t.response.run_id}</span>
                    <button
                      type="button"
                      className="chip"
                      onClick={() => handleCopy(t.id, t.response.generated_text)}
                    >
                      {copiedId === t.id ? (
                        <Check size={12} style={{ verticalAlign: "middle" }} />
                      ) : (
                        <Copy size={12} style={{ verticalAlign: "middle" }} />
                      )}{" "}
                      {copiedId === t.id ? "Copied" : "Copy"}
                    </button>
                  </div>
                </div>
              </div>
            </div>
          ))}

          {loading && (
            <div className="msg-assistant">
              <div style={{ paddingTop: 4 }}>
                <SupraSparkIcon size={20} />
              </div>
              <div className="msg-body">
                <div className="msg-content" style={{ color: "var(--text-secondary)" }}>
                  Generating tokens with {useKvCache ? "KV cache" : "full attention"}...
                </div>
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      <div className="composer-dock">{composerElement}</div>
    </div>
  );
}
