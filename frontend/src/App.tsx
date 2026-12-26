import { useCallback, useEffect, useState } from "react";
import {
  BookOpen,
  Bot,
  ClipboardCheck,
  Cpu,
  Gauge,
  Menu,
  RefreshCw,
  Server,
  Sparkles,
} from "lucide-react";
import { api } from "./api";
import { AgentView } from "./components/AgentView";
import { CorpusBenchView } from "./components/CorpusBenchView";
import { EvalsView } from "./components/EvalsView";
import { McpView } from "./components/McpView";
import { PlaygroundView, type ChatTurn } from "./components/PlaygroundView";
import { RagView } from "./components/RagView";
import {
  Sidebar,
  SupraSparkIcon,
  type ChatSession,
  type NavTab,
} from "./components/Sidebar";
import { TelemetryView } from "./components/TelemetryView";
import type { CorpusStatus, HealthStatus, RunSummary } from "./types";

const PHASE_TABS: { id: NavTab; label: string; shortLabel: string; icon: "rag" | "evals" | "mcp" | "agent" }[] = [
  { id: "rag", label: "RAG Docs", shortLabel: "RAG", icon: "rag" },
  { id: "evals", label: "RAG Evals", shortLabel: "Evals", icon: "evals" },
  { id: "mcp", label: "MCP Server", shortLabel: "MCP", icon: "mcp" },
  { id: "agent", label: "AI Agent", shortLabel: "Agent", icon: "agent" },
];

interface StoredSession extends ChatSession {
  turns: ChatTurn[];
}

const STORAGE_KEY = "supra_studio_sessions_v1";

function loadSessions(): StoredSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    return JSON.parse(raw) as StoredSession[];
  } catch {
    return [];
  }
}

export default function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<NavTab>("playground");
  const [showTuning, setShowTuning] = useState(false);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [corpus, setCorpus] = useState<CorpusStatus | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [apiError, setApiError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const [sessions, setSessions] = useState<StoredSession[]>(() => loadSessions());
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, 20)));
    } catch {
      // ignore storage quota errors
    }
  }, [sessions]);

  const loadAll = useCallback(async () => {
    setRefreshing(true);
    try {
      const [h, r, c] = await Promise.all([
        api.health(),
        api.listRuns(),
        api.corpusStatus(),
      ]);
      setHealth(h);
      setRuns(r.runs);
      setCorpus(c);
      setApiError(null);
      setSelectedRunId((prev) => {
        if (prev && r.runs.some((run) => run.run_id === prev)) return prev;
        return r.runs[0]?.run_id ?? "";
      });
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "Unable to reach Supra backend at http://127.0.0.1:8000"
      );
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null;
  const activeTurns = activeSession?.turns ?? [];

  function handleNewChat() {
    setActiveSessionId(null);
    setActiveTab("playground");
  }

  function handleAppendTurn(turn: ChatTurn) {
    if (activeSessionId) {
      setSessions((prev) =>
        prev.map((s) =>
          s.id === activeSessionId ? { ...s, turns: [...s.turns, turn] } : s
        )
      );
    } else {
      const newId = `sess-${Date.now()}`;
      const title = turn.prompt.replace(/\s+/g, " ").trim().slice(0, 36) || "New prompt";
      const created: StoredSession = {
        id: newId,
        title,
        runId: turn.response.run_id,
        createdAt: Date.now(),
        turns: [turn],
      };
      setSessions((prev) => [created, ...prev]);
      setActiveSessionId(newId);
    }
  }

  return (
    <div className="studio-layout">
      <Sidebar
        collapsed={sidebarCollapsed}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onNewChat={handleNewChat}
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={setSelectedRunId}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={(id) => {
          setActiveSessionId(id);
          setMobileMenuOpen(false);
        }}
        onToggleTuning={() => setShowTuning((v) => !v)}
      />

      <div className="main-canvas">
        {/* Top Utility Bar */}
        <header className="canvas-topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-only-btn"
              onClick={() => setMobileMenuOpen(true)}
              title="Open menu"
              aria-label="Open navigation menu"
            >
              <Menu size={19} />
            </button>
            <div
              className="mobile-brand"
              onClick={() => {
                handleNewChat();
                setMobileMenuOpen(false);
              }}
            >
              <SupraSparkIcon size={22} />
              <span>Supra</span>
            </div>
            {apiError && (
              <span className="badge err api-offline-pill">
                API Offline · run uvicorn backend.app:app --port 8000
              </span>
            )}
          </div>

          <div className="topbar-right">
            <button
              type="button"
              className="pill-btn-dark"
              onClick={() => setActiveTab("telemetry")}
              title="Hardware & API status"
            >
              <span className={`status-dot ${apiError ? "offline" : ""}`} />
              <Cpu size={14} />
              <span className="hide-xs">{health ? health.device.toUpperCase() : "LOCAL"}</span>
            </button>

            <button
              type="button"
              className="pill-btn-upgrade"
              onClick={() => setActiveTab("corpus")}
              title="Open KV-Cache Benchmark & Corpus Prep"
            >
              <Sparkles size={14} />
              <span className="hide-xs">KV Bench</span>
            </button>

            <button
              type="button"
              className="icon-btn"
              onClick={loadAll}
              disabled={refreshing}
              title="Refresh checkpoints & telemetry"
            >
              <RefreshCw size={16} />
            </button>
          </div>
        </header>

        {/* Responsive 4-Phase Section Tabs */}
        <nav className="phase-tabs-bar" aria-label="AI Engineering Phases">
          {PHASE_TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                className={`phase-tab-pill ${isActive ? "active" : ""}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.icon === "rag" && <BookOpen size={14} />}
                {tab.icon === "evals" && <ClipboardCheck size={14} />}
                {tab.icon === "mcp" && <Server size={14} />}
                {tab.icon === "agent" && <Bot size={14} />}
                <span className="phase-label-full">{tab.label}</span>
                <span className="phase-label-short">{tab.shortLabel}</span>
              </button>
            );
          })}
        </nav>

        {/* Active View */}
        {activeTab === "playground" && (
          <PlaygroundView
            runs={runs}
            selectedRunId={selectedRunId}
            onSelectRun={setSelectedRunId}
            turns={activeTurns}
            onAppendTurn={handleAppendTurn}
            showTuning={showTuning}
            onToggleTuning={() => setShowTuning((v) => !v)}
            onGoToCorpus={() => setActiveTab("corpus")}
            onGoToTelemetry={() => setActiveTab("telemetry")}
          />
        )}

        {activeTab === "rag" && (
          <div className="view-scroll">
            <div className="view-container">
              <RagView />
            </div>
          </div>
        )}

        {activeTab === "evals" && (
          <div className="view-scroll">
            <div className="view-container">
              <EvalsView />
            </div>
          </div>
        )}

        {activeTab === "mcp" && (
          <div className="view-scroll">
            <div className="view-container">
              <McpView />
            </div>
          </div>
        )}

        {activeTab === "agent" && (
          <div className="view-scroll">
            <div className="view-container">
              <AgentView />
            </div>
          </div>
        )}

        {activeTab === "telemetry" && (
          <div className="view-scroll">
            <div className="view-container">
              <TelemetryView
                runs={runs}
                selectedRunId={selectedRunId}
                onSelectRun={setSelectedRunId}
              />
            </div>
          </div>
        )}

        {activeTab === "corpus" && (
          <div className="view-scroll">
            <div className="view-container">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 10,
                  marginBottom: 16,
                }}
              >
                <Gauge size={18} color="#60a5fa" />
                <h2 style={{ margin: 0, fontSize: "1.1rem", fontWeight: 600 }}>
                  Corpus Preparation &amp; KV-Cache Benchmark
                </h2>
              </div>
              <CorpusBenchView
                corpus={corpus}
                runs={runs}
                selectedRunId={selectedRunId}
                onCorpusUpdated={(updated) => setCorpus(updated)}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
