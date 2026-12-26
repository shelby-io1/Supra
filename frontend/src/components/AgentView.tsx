import { useCallback, useEffect, useState } from "react";
import {
  ArrowUp,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  RefreshCw,
  Wrench,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type {
  AgentRunResponse,
  McpToolsResponse,
  OllamaStatus,
} from "../types";
import { SupraSparkIcon } from "./Sidebar";

const PRESET_TASKS = [
  {
    label: "GitHub Issues → Propose Fix",
    value:
      "Check open GitHub issues on shelby-io1/Supra, inspect the relevant files in the repo, and propose a concrete code fix.",
  },
  {
    label: "Run 10-Q RAG Eval",
    value:
      "Run a 10-question RAG evaluation using our MCP tool and summarize Recall@k, MRR, and any weak categories.",
  },
  {
    label: "Inspect Repo Architecture",
    value:
      "List the files in backend/ and mcp_server/, read key entrypoints, and summarize how Supra's RAG, Evals, and MCP server connect.",
  },
  {
    label: "Search Codebase",
    value:
      "Search the codebase for 'ollama_chat' and explain every place where Supra calls local Ollama.",
  },
];

export function AgentView() {
  const [ollama, setOllama] = useState<OllamaStatus | null>(null);
  const [mcp, setMcp] = useState<McpToolsResponse | null>(null);
  const [showTools, setShowTools] = useState(false);

  const [chatModel, setChatModel] = useState("llama3.2");
  const [maxSteps, setMaxSteps] = useState(6);
  const [task, setTask] = useState("");

  const [runs, setRuns] = useState<AgentRunResponse[]>([]);
  const [expandedObs, setExpandedObs] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshState = useCallback(async () => {
    try {
      const [ol, tools] = await Promise.all([
        api.ollamaStatus(),
        api.mcpTools(),
      ]);
      setOllama(ol);
      setMcp(tools);
      if (ol.online && ol.models.length > 0) {
        const nonEmbed = ol.models.filter((m) => !m.toLowerCase().includes("embed"));
        if (nonEmbed.length > 0) setChatModel(nonEmbed[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load agent & MCP state.");
    }
  }, []);

  useEffect(() => {
    refreshState();
  }, [refreshState]);

  async function handleRun(overrideTask?: string) {
    const prompt = (overrideTask ?? task).trim();
    if (!prompt || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.agentRun({
        task: prompt,
        chat_model: chatModel,
        max_steps: maxSteps,
        temperature: 0.1,
      });
      setRuns((prev) => [res, ...prev]);
      setTask("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Agent execution failed.");
    } finally {
      setBusy(false);
    }
  }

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
          <Bot size={19} color="#38bdf8" />
          <h2 style={{ margin: 0, fontSize: "1.12rem", fontWeight: 600 }}>
            Actionable AI Agent · Custom MCP Server
          </h2>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span className={`badge ${ollama?.online ? "ok" : "err"}`}>
            {ollama?.online ? `Ollama: ${chatModel}` : "Ollama Offline"}
          </span>
          <button
            type="button"
            className="chip"
            onClick={() => setShowTools((v) => !v)}
          >
            <Wrench size={12} style={{ verticalAlign: "middle" }} />{" "}
            {mcp ? `${mcp.tools.length} MCP Tools` : "MCP Tools"}{" "}
            {showTools ? (
              <ChevronUp size={12} style={{ verticalAlign: "middle" }} />
            ) : (
              <ChevronDown size={12} style={{ verticalAlign: "middle" }} />
            )}
          </button>
          <button type="button" className="chip" onClick={refreshState}>
            <RefreshCw size={12} style={{ verticalAlign: "middle" }} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {/* Collapsible MCP Tool Registry Inspector */}
      {showTools && mcp && (
        <div
          style={{
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
            borderRadius: 14,
            padding: 16,
            display: "flex",
            flexDirection: "column",
            gap: 10,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <div style={{ fontWeight: 600, fontSize: "0.9rem" }}>
              {mcp.server} (MCP {mcp.protocol_version})
            </div>
            <code style={{ fontSize: "0.76rem", color: "#38bdf8" }}>{mcp.stdio_command}</code>
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
              gap: 8,
            }}
          >
            {mcp.tools.map((t) => (
              <div
                key={t.name}
                style={{
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border)",
                }}
              >
                <div className="mono" style={{ fontSize: "0.8rem", color: "#67e8f9", fontWeight: 600 }}>
                  {t.name}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)", marginTop: 4 }}>
                  {t.description}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Agent Controls & Presets */}
      <div
        style={{
          background: "var(--bg-surface)",
          border: "1px solid var(--border)",
          borderRadius: 14,
          padding: 16,
          display: "flex",
          flexDirection: "column",
          gap: 12,
        }}
      >
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
            gap: 12,
          }}
        >
          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Ollama Agent Model
            {ollama?.online && ollama.models.length > 0 ? (
              <select
                className="composer-select"
                value={chatModel}
                onChange={(e) => setChatModel(e.target.value)}
                style={{ width: "100%", padding: "6px 10px" }}
              >
                {ollama.models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={chatModel}
                onChange={(e) => setChatModel(e.target.value)}
                style={{
                  background: "var(--bg-input)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  padding: "6px 10px",
                  color: "var(--text-primary)",
                  fontSize: "0.82rem",
                }}
              />
            )}
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Max Tool Steps: {maxSteps}
            <input
              type="range"
              min={1}
              max={10}
              value={maxSteps}
              onChange={(e) => setMaxSteps(parseInt(e.target.value, 10))}
            />
          </label>
        </div>

        <div className="preset-row">
          {PRESET_TASKS.map((p) => (
            <button
              key={p.label}
              type="button"
              className="chip"
              onClick={() => setTask(p.value)}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="composer-pill">
          <input
            type="text"
            className="composer-input"
            value={task}
            onChange={(e) => setTask(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleRun();
              }
            }}
            placeholder="Give Supra Agent a task (e.g. read GitHub issues and propose a fix)..."
            disabled={busy}
          />
          <button
            type="button"
            className={`send-circle ${task.trim() ? "ready" : ""}`}
            onClick={() => handleRun()}
            disabled={busy || !task.trim()}
            title="Run Actionable Agent"
          >
            <ArrowUp size={17} />
          </button>
        </div>
      </div>

      {busy && (
        <div className="msg-assistant">
          <div style={{ paddingTop: 4 }}>
            <SupraSparkIcon size={22} />
          </div>
          <div className="msg-body">
            <div className="msg-content" style={{ color: "var(--text-secondary)" }}>
              Supra Agent is reasoning &amp; executing MCP tools with {chatModel}...
            </div>
          </div>
        </div>
      )}

      {/* Agent Runs & Step-by-Step Traces */}
      {runs.map((run, idx) => (
        <div
          key={`${idx}-${run.total_ms}`}
          style={{
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
            borderRadius: 14,
            padding: 16,
            display: "flex",
            flexDirection: "column",
            gap: 14,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
            <div style={{ fontWeight: 600, fontSize: "0.92rem" }}>{run.task}</div>
            <div style={{ display: "flex", gap: 6 }}>
              <span className="badge cyan">{run.model}</span>
              <span className="badge ok">{run.steps_taken} steps</span>
              <span className="badge">{(run.total_ms / 1000).toFixed(2)}s</span>
            </div>
          </div>

          {/* Trace Timeline */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {run.trace.map((s) => {
              const obsKey = `${idx}-${s.step}`;
              const isOpen = !!expandedObs[obsKey];
              return (
                <div
                  key={obsKey}
                  style={{
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: "var(--bg-input)",
                    border: "1px solid var(--border)",
                    fontSize: "0.8rem",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                      {s.ok ? (
                        <CheckCircle2 size={14} color="#34d399" />
                      ) : (
                        <XCircle size={14} color="#fb7185" />
                      )}
                      <span className="mono" style={{ color: "var(--text-muted)", fontSize: "0.74rem" }}>
                        Step {s.step}
                      </span>
                      {s.tool ? (
                        <span className="badge cyan">{s.tool}</span>
                      ) : (
                        <span className="badge ok">Final Answer</span>
                      )}
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                        {s.duration_ms.toFixed(0)} ms
                      </span>
                      {s.tool && s.observation && (
                        <button
                          type="button"
                          className="chip"
                          onClick={() =>
                            setExpandedObs((prev) => ({ ...prev, [obsKey]: !isOpen }))
                          }
                        >
                          {isOpen ? "Hide output" : "View output"}
                        </button>
                      )}
                    </div>
                  </div>
                  {s.thought && (
                    <div style={{ color: "var(--text-secondary)", marginTop: 6 }}>{s.thought}</div>
                  )}
                  {s.tool && s.arguments && (
                    <pre
                      className="mono"
                      style={{
                        margin: "6px 0 0",
                        fontSize: "0.72rem",
                        color: "#bae6fd",
                        overflowX: "auto",
                      }}
                    >
                      {JSON.stringify(s.arguments)}
                    </pre>
                  )}
                  {isOpen && s.observation && (
                    <pre
                      className="mono"
                      style={{
                        margin: "8px 0 0",
                        padding: 8,
                        borderRadius: 8,
                        background: "#0b0c10",
                        fontSize: "0.72rem",
                        color: "#cbd5e1",
                        maxHeight: 220,
                        overflow: "auto",
                        whiteSpace: "pre-wrap",
                      }}
                    >
                      {s.observation}
                    </pre>
                  )}
                </div>
              );
            })}
          </div>

          {/* Final Answer */}
          <div className="msg-assistant">
            <div style={{ paddingTop: 4 }}>
              <SupraSparkIcon size={22} />
            </div>
            <div className="msg-body">
              <div className="msg-content" style={{ whiteSpace: "pre-wrap" }}>
                {run.final_answer}
              </div>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
