import type {
  AgentRunResponse,
  BenchmarkRequest,
  BenchmarkResponse,
  CorpusStatus,
  EvalDatasetInfo,
  EvalRunResponse,
  EvalRunSummary,
  GenerateRequest,
  GenerateResponse,
  HealthStatus,
  McpToolsResponse,
  OllamaStatus,
  RagIndexStatus,
  RagIngestResponse,
  RagQueryResponse,
  RunMetricsResponse,
  RunSummary,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<HealthStatus>("/health"),
  listRuns: () => request<{ runs: RunSummary[] }>("/runs"),
  getRunMetrics: (runId: string) =>
    request<RunMetricsResponse>(`/runs/${encodeURIComponent(runId)}/metrics`),
  generate: (payload: GenerateRequest) =>
    request<GenerateResponse>("/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  benchmark: (payload: BenchmarkRequest) =>
    request<BenchmarkResponse>("/benchmark", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  corpusStatus: () => request<CorpusStatus>("/corpus/status"),
  prepareCorpus: (ingestFromPdf: boolean, useBpe = false) =>
    request<{ status: string; corpus: CorpusStatus }>("/corpus/prepare", {
      method: "POST",
      body: JSON.stringify({
        ingest_from_pdf: ingestFromPdf,
        use_bpe: useBpe,
      }),
    }),
  ollamaStatus: () => request<OllamaStatus>("/ollama/status"),
  ragDocuments: () => request<RagIndexStatus>("/rag/documents"),
  ragIngest: (payload: {
    filename: string;
    content_text?: string;
    content_base64?: string;
    chunk_size?: number;
    chunk_overlap?: number;
    embed_model?: string | null;
  }) =>
    request<RagIngestResponse>("/rag/ingest", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  ragDeleteDocument: (docId: string) =>
    request<{ deleted: string; index: RagIndexStatus }>(
      `/rag/documents/${encodeURIComponent(docId)}`,
      { method: "DELETE" }
    ),
  ragQuery: (payload: {
    question: string;
    chat_model: string;
    embed_model?: string | null;
    top_k?: number;
    mode?: "hybrid" | "dense" | "bm25";
    temperature?: number;
    history?: { role: string; content: string }[];
  }) =>
    request<RagQueryResponse>("/rag/query", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  evalsDataset: () => request<EvalDatasetInfo>("/evals/dataset"),
  evalsSeed: (payload?: {
    chunk_size?: number;
    chunk_overlap?: number;
    embed_model?: string | null;
  }) =>
    request<{
      seeded_count: number;
      warnings: string[];
      index: RagIndexStatus;
    }>("/evals/seed", {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }),
  evalsRun: (payload: {
    top_k: number;
    mode: "hybrid" | "dense" | "bm25";
    limit: number;
    evaluate_generation: boolean;
    chat_model: string;
    embed_model?: string | null;
  }) =>
    request<EvalRunResponse>("/evals/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  evalsHistory: () => request<{ runs: EvalRunSummary[] }>("/evals/history"),
  mcpTools: () => request<McpToolsResponse>("/mcp/tools"),
  mcpCall: (name: string, args: Record<string, unknown>) =>
    request<{ tool: string; ok: boolean; result: unknown }>("/mcp/call", {
      method: "POST",
      body: JSON.stringify({ name, arguments: args }),
    }),
  agentRun: (payload: {
    task: string;
    chat_model: string;
    max_steps?: number;
    temperature?: number;
  }) =>
    request<AgentRunResponse>("/agent/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
