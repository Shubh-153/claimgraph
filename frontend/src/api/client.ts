export interface HealthResponse {
  status: string;
  dependencies: Record<string, string>;
}

export interface GraphNode {
  id: string;
  claim_id?: string;
  arxiv_id?: string;
  paper_title?: string;
  year?: number;
  statement?: string;
  claim_type?: string;
  section_ref?: string;
  quantitative_value?: string | null;
  conditions?: Record<string, unknown> | null;
  methods?: string[];
  datasets?: string[];
  metrics?: string[];
}

export interface GraphEdge {
  source: string;
  target: string;
  type?: string;
  label?: string;
  data?: {
    label?: string;
    condition_delta?: string | null;
    explanation?: string | null;
    confidence?: number | null;
    [key: string]: unknown;
  };
}

export interface GraphStats {
  node_count: number;
  edge_count: number;
  edge_type_counts: Record<string, number>;
}

export interface GraphPayload {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats?: GraphStats;
}

export interface ClaimEvaluationItem {
  dataset?: {
    canonical_name?: string;
    name?: string;
    [key: string]: unknown;
  } | null;
  score?: string | number | null;
  split?: string | null;
}

export interface ClaimDetailEdge {
  edge_type: string;
  label: string;
  condition_delta?: string | null;
  explanation?: string | null;
  confidence?: number | null;
  direction: "incoming" | "outgoing";
  other_claim_id: string;
  other_statement: string;
  other_arxiv_id?: string | null;
}

export interface ClaimDetailResponse {
  claim: {
    claim_id?: string;
    statement?: string;
    claim_type?: string;
    section_ref?: string;
    verbatim_span?: string;
    quantitative_value?: string | null;
    conditions?: Record<string, unknown> | null;
    [key: string]: unknown;
  };
  paper: {
    arxiv_id?: string;
    title?: string;
    year?: number;
    s3_key?: string;
    [key: string]: unknown;
  };
  methods: Array<{ canonical_name?: string; name?: string } | string>;
  evaluations: ClaimEvaluationItem[];
  metrics: Array<{ name?: string; canonical_name?: string } | string>;
  edges: ClaimDetailEdge[];
  conditions?: Record<string, unknown> | null;
  chunk: {
    chunk_id?: string | null;
    content?: string | null;
  };
  pdf_url?: string | null;
}

export interface VerifiedCitationRef {
  arxiv_id: string;
  section_ref?: string | null;
}

export interface TraceRecord {
  stage?: string;
  model?: string;
  key_slot?: string;
  fallback_from?: string | null;
  status?: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  thoughts_tokens?: number;
  latency_ms?: number;
  error?: string | null;
  [key: string]: unknown;
}

export interface TraceSummary {
  calls?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  thoughts_tokens?: number;
  total_tokens?: number;
  total_latency_ms?: number;
  [key: string]: unknown;
}

export type QueryStreamEvent =
  | {
      type: "intent";
      intent: string;
      entities: string[];
      model?: string;
    }
  | {
      type: "tool_call";
      name: string;
      args?: Record<string, unknown>;
    }
  | {
      type: "tool_result";
      name: string;
      count?: number;
      claim_ids?: string[];
      summary?: Record<string, unknown>;
    }
  | {
      type: "token";
      text: string;
      model?: string;
    }
  | {
      type: "grounding";
      verified_citations: VerifiedCitationRef[];
      dropped_sentences: number;
    }
  | {
      type: "error";
      error: string;
    }
  | {
      type: "done";
      trace_id: string;
      telemetry?: TraceSummary;
      gemini_calls?: TraceRecord[];
    };

export interface UploadPaperResponse {
  job_id: string;
  arxiv_id: string;
  status: string;
}

export type IngestStage = "stored" | "extracted" | "resolved" | "classified" | "inserted";

export interface JobEvent {
  job_id: string;
  arxiv_id: string;
  stage: IngestStage | string;
  status: "queued" | "running" | "completed" | "failed" | string;
  detail?: {
    error?: string;
    claims_count?: number;
    [key: string]: unknown;
  };
  timestamp?: string;
}

export interface ThesisProposal {
  title: string;
  problem_statement: string;
  untested_pair: string;
  target_dataset: string;
  target_metrics: string[];
  starter_baselines: string[];
  rationale: string;
  supporting_arxiv_ids: string[];
}

export interface StructuralHoleClaimRef {
  claim_id: string;
  arxiv_id: string;
  section_ref?: string;
  statement: string;
}

export interface StructuralHole {
  method: string;
  dataset: string;
  method_degree: number;
  dataset_degree: number;
  centrality_score: number;
  known_metrics: string[];
  method_claims?: StructuralHoleClaimRef[];
  dataset_claims?: StructuralHoleClaimRef[];
}

export interface ConflictCluster {
  method: string;
  dataset: string;
  contradiction_count: number;
  limitation_count: number;
  total_claims: number;
  density_score: number;
  metrics: string[];
  cluster_claims?: Array<StructuralHoleClaimRef & { claim_type?: string }>;
  conflict_edges?: Array<{
    source_claim_id?: string;
    source_arxiv_id?: string;
    target_claim_id?: string;
    target_arxiv_id?: string;
    label?: string;
    condition_delta?: string | null;
    explanation?: string | null;
  }>;
}

export interface GapDiscoveryResponse {
  proposals: ThesisProposal[];
  structural_holes: StructuralHole[];
  conflict_clusters: ConflictCluster[];
  subgraph: GraphPayload;
  grounding: {
    dropped_sentences: number;
    verified_citations: VerifiedCitationRef[];
  };
  trace: {
    summary: TraceSummary;
    records: TraceRecord[];
  };
}

export interface MissingBaseline {
  method: string;
  dataset: string;
  arxiv_id: string;
  reported_metric?: string | null;
}

export interface CounterClaimFinding {
  arxiv_id: string;
  statement: string;
  condition_delta: string;
}

export interface DraftEntitiesExtraction {
  methods: string[];
  datasets: string[];
  metrics: string[];
  hypotheses: string[];
}

export interface ReviewAuditResponse {
  summary: string;
  critique_items: string[];
  missing_baselines: MissingBaseline[];
  counter_claims: CounterClaimFinding[];
  bibtex_entries: string[];
  extracted_entities: DraftEntitiesExtraction;
  grounding: {
    dropped_sentences: number;
    verified_arxiv_ids: string[];
  };
  trace: {
    summary: TraceSummary;
    records: TraceRecord[];
  };
}

export interface ExportResponse {
  kind: "markdown" | "bibtex";
  filename: string;
  s3_key: string;
  download_url: string;
  paper_count: number;
  content: string;
}

export interface TraceToolStep {
  type: "intent" | "tool_call" | "tool_result" | "error";
  name: string;
  detail?: string;
  model?: string;
  args?: Record<string, unknown>;
  count?: number;
}

export interface TraceDrawerState {
  source: string;
  steps: TraceToolStep[];
  geminiCalls: TraceRecord[];
  telemetry: TraceSummary;
  grounding: {
    verifiedCitations: VerifiedCitationRef[];
    droppedSentences: number;
  };
  isStreaming?: boolean;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api";

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown; message?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (typeof body.message === "string") return body.message;
  } catch {
    // ignore JSON parse failure on plain text errors
  }
  return `Request failed with HTTP ${res.status}`;
}

export async function consumeSseStream<T>(
  response: Response,
  onEvent: (event: T) => void,
  signal?: AbortSignal,
): Promise<void> {
  if (!response.body) {
    throw new Error("Streaming response body unavailable.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const flushFrame = (frame: string) => {
    const dataLines: string[] = [];
    for (const rawLine of frame.split(/\r?\n/)) {
      if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const rawJson = dataLines.join("\n").trim();
    if (!rawJson) return;
    try {
      const parsed = JSON.parse(rawJson) as T;
      onEvent(parsed);
    } catch {
      // ignore non-JSON keepalive comments or malformed partial frames
    }
  };

  try {
    while (true) {
      if (signal?.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let boundaryIdx = buffer.search(/\r?\n\r?\n/);
      while (boundaryIdx !== -1) {
        const sepMatch = buffer.slice(boundaryIdx).match(/^\r?\n\r?\n/);
        const sepLen = sepMatch ? sepMatch[0].length : 2;
        const frame = buffer.slice(0, boundaryIdx);
        buffer = buffer.slice(boundaryIdx + sepLen);
        flushFrame(frame);
        boundaryIdx = buffer.search(/\r?\n\r?\n/);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      flushFrame(buffer);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as HealthResponse;
}

export async function fetchGraph(params?: {
  year?: number;
  year_min?: number;
  year_max?: number;
  method?: string;
  dataset?: string;
  edge_type?: string;
  limit?: number;
}): Promise<GraphPayload> {
  const search = new URLSearchParams();
  if (params?.year !== undefined) search.set("year", String(params.year));
  if (params?.year_min !== undefined) search.set("year_min", String(params.year_min));
  if (params?.year_max !== undefined) search.set("year_max", String(params.year_max));
  if (params?.method?.trim()) search.set("method", params.method.trim());
  if (params?.dataset?.trim()) search.set("dataset", params.dataset.trim());
  if (params?.edge_type?.trim()) search.set("edge_type", params.edge_type.trim());
  if (params?.limit !== undefined) search.set("limit", String(params.limit));

  const qs = search.toString();
  const res = await fetch(`${API_BASE}/graph${qs ? `?${qs}` : ""}`);
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as GraphPayload;
}

export async function fetchClaimDetail(claimId: string): Promise<ClaimDetailResponse> {
  const res = await fetch(`${API_BASE}/claims/${encodeURIComponent(claimId)}`);
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as ClaimDetailResponse;
}

export async function streamQuery(
  payload: { query: string; filters?: Record<string, unknown>; top_k?: number },
  onEvent: (event: QueryStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/query`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  await consumeSseStream<QueryStreamEvent>(res, onEvent, signal);
}

export async function uploadPaper(
  file: File,
  opts?: { arxiv_id?: string; title?: string },
): Promise<UploadPaperResponse> {
  const form = new FormData();
  form.append("file", file);
  if (opts?.arxiv_id?.trim()) form.append("arxiv_id", opts.arxiv_id.trim());
  if (opts?.title?.trim()) form.append("title", opts.title.trim());

  const res = await fetch(`${API_BASE}/papers/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as UploadPaperResponse;
}

export async function subscribeJobEvents(
  jobId: string,
  onEvent: (event: JobEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`, {
    method: "GET",
    headers: { Accept: "text/event-stream" },
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  await consumeSseStream<JobEvent>(res, onEvent, signal);
}

export async function discoverGaps(payload: {
  topic?: string;
  method?: string;
  dataset?: string;
  limit?: number;
}): Promise<GapDiscoveryResponse> {
  const res = await fetch(`${API_BASE}/gaps`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as GapDiscoveryResponse;
}

export async function reviewDraft(input: {
  abstract?: string;
  file?: File;
}): Promise<ReviewAuditResponse> {
  let res: Response;
  if (input.file) {
    const form = new FormData();
    form.append("file", input.file);
    res = await fetch(`${API_BASE}/review`, {
      method: "POST",
      body: form,
    });
  } else {
    res = await fetch(`${API_BASE}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ abstract: input.abstract ?? "" }),
    });
  }
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as ReviewAuditResponse;
}

export async function exportArtifact(
  kind: "markdown" | "bibtex",
  params?: { arxiv_ids?: string[]; topic?: string; method?: string; dataset?: string },
): Promise<ExportResponse> {
  const search = new URLSearchParams();
  if (params?.arxiv_ids?.length) {
    for (const id of params.arxiv_ids) {
      search.append("arxiv_ids", id);
    }
  }
  if (params?.topic?.trim()) search.set("topic", params.topic.trim());
  if (params?.method?.trim()) search.set("method", params.method.trim());
  if (params?.dataset?.trim()) search.set("dataset", params.dataset.trim());
  const qs = search.toString();

  const res = await fetch(`${API_BASE}/export/${kind}${qs ? `?${qs}` : ""}`);
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as ExportResponse;
}
