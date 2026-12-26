import type {
  BenchmarkRequest,
  BenchmarkResponse,
  CorpusStatus,
  GenerateRequest,
  GenerateResponse,
  HealthStatus,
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
};
