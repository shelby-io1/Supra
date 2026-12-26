export interface HealthStatus {
  status: string;
  device: string;
  torch_version: string;
  cuda_available: boolean;
  runs_count: number;
  corpus_ready: boolean;
}

export interface ModelConfig {
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  dropout: number;
  bias: boolean;
}

export interface RunSummary {
  run_id: string;
  preset?: string;
  created_at?: string;
  device?: string;
  tokenizer?: string;
  has_checkpoint: boolean;
  checkpoint_bytes: number;
  has_metrics: boolean;
  metric_points: number;
  config?: ModelConfig;
  num_parameters?: number;
  num_parameters_non_embedding?: number;
  flops_per_step?: number;
  best_val_loss?: number;
  best_val_ppl?: number;
  latest_step?: number;
  latest_train_loss?: number;
  latest_val_loss?: number;
  latest_val_ppl?: number;
  final_step?: number;
  elapsed_sec?: number;
}

export interface MetricPoint {
  step: number;
  train_loss: number;
  val_loss: number;
  train_ppl: number;
  val_ppl: number;
  lr: number;
  tokens_per_sec: number;
  ms_per_step: number;
  gflops_per_sec?: number;
  flops_per_step?: number;
  elapsed_sec?: number;
}

export interface RunMetricsResponse {
  run_id: string;
  summary: RunSummary;
  points: MetricPoint[];
}

export interface GenerateRequest {
  run_id: string;
  prompt: string;
  max_tokens: number;
  temperature: number;
  top_k: number;
  use_kv_cache: boolean;
}

export interface GenerateResponse {
  run_id: string;
  prompt: string;
  generated_text: string;
  completion_text: string;
  token_count: number;
  latency_ms: number;
  tokens_per_sec: number;
  use_kv_cache: boolean;
  device: string;
}

export interface BenchmarkRequest {
  run_id?: string | null;
  preset?: string;
  prompt_len: number;
  max_new_tokens: number;
}

export interface BenchmarkResponse {
  device: string;
  prompt_len: number;
  max_new_tokens: number;
  no_cache_ms: number;
  kv_cache_ms: number;
  no_cache_tok_s: number;
  kv_cache_tok_s: number;
  speedup: number;
  model_label: string;
  config: ModelConfig;
  num_parameters: number;
}

export interface CorpusStatus {
  pdf_exists: boolean;
  pdf_path: string;
  pdf_bytes: number;
  input_txt_exists: boolean;
  input_txt_bytes: number;
  input_txt_lines: number;
  train_bin_exists: boolean;
  val_bin_exists: boolean;
  meta_pkl_exists: boolean;
  ready_for_training: boolean;
  meta: {
    tokenizer: string;
    vocab_size: number;
    train_tokens: number;
    val_tokens: number;
    total_chars: number;
    dtype: string;
  } | null;
  preview: string;
}

export interface OllamaStatus {
  online: boolean;
  base_url: string;
  models: string[];
  error: string | null;
}

export interface RagDocumentSummary {
  doc_id: string;
  source: string;
  chunk_count: number;
  char_count: number;
  has_embeddings: boolean;
  embed_model: string | null;
}

export interface RagIndexStatus {
  document_count: number;
  chunk_count: number;
  has_dense_embeddings: boolean;
  embedding_dim: number;
  embed_model: string | null;
  documents: RagDocumentSummary[];
}

export interface RagCitation {
  rank: number;
  chunk_id: string;
  doc_id: string;
  source: string;
  chunk_index: number;
  text: string;
  score: number;
  dense_score: number | null;
  bm25_score: number;
}

export interface RagIngestResponse {
  document: RagDocumentSummary;
  warning: string | null;
  index: RagIndexStatus;
}

export interface RagQueryResponse {
  question: string;
  answer: string;
  model: string;
  effective_mode: string;
  retrieval_ms: number;
  generation_ms: number;
  tokens_per_sec: number;
  citations: RagCitation[];
}

export interface EvalDatasetInfo {
  total_questions: number;
  corpus_documents: string[];
  categories: Record<string, number>;
}

export interface EvalCategoryMetric {
  total: number;
  recall_at_k: number;
  mrr: number;
  context_keyword_recall: number;
  answer_accuracy: number | null;
}

export interface EvalRunSummary {
  eval_id: string;
  timestamp: string;
  num_questions: number;
  top_k: number;
  requested_mode: string;
  effective_mode: string;
  evaluate_generation: boolean;
  chat_model: string | null;
  recall_at_k: number;
  mrr: number;
  context_keyword_recall: number;
  p50_retrieval_ms: number;
  p95_retrieval_ms: number;
  answer_accuracy: number | null;
  citation_rate: number | null;
  avg_generation_ms: number | null;
  generation_errors: number;
  elapsed_sec: number;
  by_category: Record<string, EvalCategoryMetric>;
}

export interface EvalQuestionResult {
  id: string;
  category: string;
  question: string;
  expected_source: string;
  matched_rank: number | null;
  hit: boolean;
  reciprocal_rank: number;
  context_keyword_recall: number;
  retrieval_ms: number;
  top_source: string | null;
  top_score: number;
  answer: string | null;
  answer_accuracy: number | null;
  has_citation: boolean | null;
  generation_ms: number | null;
}

export interface EvalRunResponse {
  summary: EvalRunSummary;
  results: EvalQuestionResult[];
}

export interface McpToolDef {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface McpToolsResponse {
  server: string;
  protocol_version: string;
  stdio_command: string;
  tools: McpToolDef[];
}

export interface AgentTraceStep {
  step: number;
  thought: string;
  tool: string | null;
  arguments: Record<string, unknown> | null;
  ok: boolean;
  observation: string;
  duration_ms: number;
}

export interface AgentRunResponse {
  task: string;
  final_answer: string;
  model: string;
  steps_taken: number;
  total_ms: number;
  trace: AgentTraceStep[];
}
