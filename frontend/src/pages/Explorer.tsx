import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchClaimDetail,
  fetchGraph,
  streamQuery,
  type ClaimDetailResponse,
  type GraphEdge,
  type GraphNode,
  type TraceDrawerState,
} from "../api/client";
import { CitationText } from "../components/CitationText";
import { ClaimCard } from "../components/ClaimCard";
import { GraphCanvas } from "../components/GraphCanvas";
import { TraceDrawer } from "../components/TraceDrawer";

interface ExplorerProps {
  focusArxivId?: string | null;
  onClearFocus?: () => void;
}

const SAMPLE_QUESTIONS = [
  "Compare GPTQ and AWQ accuracy and speed trade-offs on WikiText2.",
  "Where do 3-bit and 4-bit quantization papers contradict each other?",
  "What are the main limitations reported for QLoRA finetuning?",
];

const EMPTY_TRACE: TraceDrawerState = {
  source: "GraphRAG Agent",
  steps: [],
  geminiCalls: [],
  telemetry: {},
  grounding: { verifiedCitations: [], droppedSentences: 0 },
  isStreaming: false,
};

export function Explorer({ focusArxivId = null, onClearFocus }: ExplorerProps) {
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [graphLoading, setGraphLoading] = useState(false);
  const [graphError, setGraphError] = useState<string | null>(null);

  // Filter controls
  const [yearMin, setYearMin] = useState("");
  const [yearMax, setYearMax] = useState("");
  const [methodFilter, setMethodFilter] = useState("");
  const [datasetFilter, setDatasetFilter] = useState("");
  const [contradictionsOnly, setContradictionsOnly] = useState(false);

  // Selection & ClaimCard state
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [claimDetail, setClaimDetail] = useState<ClaimDetailResponse | null>(null);
  const [claimLoading, setClaimLoading] = useState(false);
  const [claimError, setClaimError] = useState<string | null>(null);
  const [highlightedArxivId, setHighlightedArxivId] = useState<string | null>(focusArxivId);

  // GraphRAG Chat & SSE state
  const [queryInput, setQueryInput] = useState("");
  const [answerText, setAnswerText] = useState("");
  const [chatError, setChatError] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [traceState, setTraceState] = useState<TraceDrawerState>(EMPTY_TRACE);
  const abortRef = useRef<AbortController | null>(null);

  const loadGraph = useCallback(
    async (overrides?: { reset?: boolean }) => {
      setGraphLoading(true);
      setGraphError(null);
      try {
        const payload = await fetchGraph(
          overrides?.reset
            ? { limit: 120 }
            : {
                year_min: yearMin.trim() ? Number(yearMin) : undefined,
                year_max: yearMax.trim() ? Number(yearMax) : undefined,
                method: methodFilter.trim() || undefined,
                dataset: datasetFilter.trim() || undefined,
                edge_type: contradictionsOnly ? "CONTRADICTS" : undefined,
                limit: 120,
              },
        );
        setNodes(payload.nodes ?? []);
        setEdges(payload.edges ?? []);
      } catch (err) {
        setGraphError(err instanceof Error ? err.message : "Failed to load claim graph.");
      } finally {
        setGraphLoading(false);
      }
    },
    [yearMin, yearMax, methodFilter, datasetFilter, contradictionsOnly],
  );

  const handleSelectClaim = useCallback(async (claimId: string, edge?: GraphEdge) => {
    setSelectedClaimId(claimId);
    setSelectedEdge(edge ?? null);
    setClaimLoading(true);
    setClaimError(null);
    try {
      const detail = await fetchClaimDetail(claimId);
      setClaimDetail(detail);
      if (detail.paper?.arxiv_id) {
        setHighlightedArxivId(detail.paper.arxiv_id);
      }
    } catch (err) {
      setClaimError(err instanceof Error ? err.message : "Failed to fetch claim evidence.");
    } finally {
      setClaimLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadGraph();
  }, [loadGraph]);

  useEffect(() => {
    if (!focusArxivId) return;
    setHighlightedArxivId(focusArxivId);
    const matching = nodes.find((n) => n.arxiv_id === focusArxivId);
    if (matching) {
      const cid = String(matching.claim_id || matching.id);
      void handleSelectClaim(cid);
    }
  }, [focusArxivId, nodes, handleSelectClaim]);

  const handleCitationBadgeClick = useCallback(
    (arxivId: string) => {
      setHighlightedArxivId(arxivId);
      const matching = nodes.find((n) => n.arxiv_id === arxivId);
      if (matching) {
        void handleSelectClaim(String(matching.claim_id || matching.id));
      }
    },
    [nodes, handleSelectClaim],
  );

  const handleRunQuery = async (overrideQuestion?: string) => {
    const q = (overrideQuestion ?? queryInput).trim();
    if (!q) return;
    if (overrideQuestion) setQueryInput(overrideQuestion);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setAnswerText("");
    setChatError(null);
    setTraceState({
      source: "GraphRAG Agent",
      steps: [],
      geminiCalls: [],
      telemetry: {},
      grounding: { verifiedCitations: [], droppedSentences: 0 },
      isStreaming: true,
    });

    const filters: Record<string, unknown> = {};
    if (methodFilter.trim()) filters.method = methodFilter.trim();
    if (datasetFilter.trim()) filters.dataset = datasetFilter.trim();

    try {
      await streamQuery(
        {
          query: q,
          filters: Object.keys(filters).length > 0 ? filters : undefined,
          top_k: 10,
        },
        (event) => {
          if (event.type === "intent") {
            setTraceState((prev) => ({
              ...prev,
              steps: [
                ...prev.steps,
                {
                  type: "intent",
                  name: event.intent,
                  model: event.model,
                  detail: event.entities.length ? `entities=[${event.entities.join(", ")}]` : "",
                },
              ],
            }));
          } else if (event.type === "tool_call") {
            setTraceState((prev) => ({
              ...prev,
              steps: [
                ...prev.steps,
                {
                  type: "tool_call",
                  name: event.name,
                  args: event.args,
                  detail: event.args ? JSON.stringify(event.args) : "",
                },
              ],
            }));
          } else if (event.type === "tool_result") {
            setTraceState((prev) => ({
              ...prev,
              steps: [
                ...prev.steps,
                {
                  type: "tool_result",
                  name: event.name,
                  count: event.count,
                  detail: event.summary ? JSON.stringify(event.summary) : "",
                },
              ],
            }));
          } else if (event.type === "token") {
            setAnswerText((prev) => prev + event.text);
          } else if (event.type === "grounding") {
            setTraceState((prev) => ({
              ...prev,
              grounding: {
                verifiedCitations: event.verified_citations,
                droppedSentences: event.dropped_sentences,
              },
            }));
          } else if (event.type === "error") {
            setChatError(event.error);
            setTraceState((prev) => ({
              ...prev,
              steps: [...prev.steps, { type: "error", name: "agent_error", detail: event.error }],
            }));
          } else if (event.type === "done") {
            setTraceState((prev) => ({
              ...prev,
              geminiCalls: event.gemini_calls ?? prev.geminiCalls,
              telemetry: event.telemetry ?? prev.telemetry,
              isStreaming: false,
            }));
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setChatError(err instanceof Error ? err.message : "Query stream failed.");
      }
    } finally {
      setIsStreaming(false);
      setTraceState((prev) => ({ ...prev, isStreaming: false }));
    }
  };

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      {/* Filter Bar */}
      <section
        style={{
          background: "var(--cg-surface)",
          border: "1px solid var(--cg-border)",
          borderRadius: "var(--cg-radius)",
          padding: "0.85rem 1.15rem",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: "0.65rem",
        }}
      >
        <input
          type="number"
          placeholder="Year ≥"
          value={yearMin}
          onChange={(e) => setYearMin(e.target.value)}
          style={{ ...inputStyle, width: "92px" }}
        />
        <input
          type="number"
          placeholder="Year ≤"
          value={yearMax}
          onChange={(e) => setYearMax(e.target.value)}
          style={{ ...inputStyle, width: "92px" }}
        />
        <input
          type="text"
          placeholder="Method (e.g. GPTQ, AWQ)"
          value={methodFilter}
          onChange={(e) => setMethodFilter(e.target.value)}
          style={{ ...inputStyle, minWidth: "170px", flex: "1 1 170px" }}
        />
        <input
          type="text"
          placeholder="Dataset (e.g. WikiText2)"
          value={datasetFilter}
          onChange={(e) => setDatasetFilter(e.target.value)}
          style={{ ...inputStyle, minWidth: "160px", flex: "1 1 160px" }}
        />
        <label
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "0.4rem",
            fontSize: "0.84rem",
            cursor: "pointer",
          }}
        >
          <input
            type="checkbox"
            checked={contradictionsOnly}
            onChange={(e) => setContradictionsOnly(e.target.checked)}
          />
          Contradictions only
        </label>
        <button type="button" onClick={() => void loadGraph()} style={primaryBtnStyle}>
          Apply Filters
        </button>
        <button
          type="button"
          onClick={() => {
            setYearMin("");
            setYearMax("");
            setMethodFilter("");
            setDatasetFilter("");
            setContradictionsOnly(false);
            setHighlightedArxivId(null);
            onClearFocus?.();
            void loadGraph({ reset: true });
          }}
          style={secondaryBtnStyle}
        >
          Reset
        </button>
        {highlightedArxivId && (
          <button
            type="button"
            onClick={() => {
              setHighlightedArxivId(null);
              onClearFocus?.();
            }}
            style={{
              ...secondaryBtnStyle,
              borderColor: "var(--cg-accent)",
              color: "var(--cg-accent)",
              fontFamily: "var(--cg-font-mono)",
              fontSize: "0.75rem",
            }}
          >
            Focus: arXiv:{highlightedArxivId} ✕
          </button>
        )}
      </section>

      {graphError && (
        <div style={errorBannerStyle}>{graphError}</div>
      )}

      {/* Graph + Evidence Inspector */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(0, 1.85fr) minmax(300px, 1fr)",
          gap: "1rem",
          alignItems: "start",
        }}
      >
        <GraphCanvas
          nodes={nodes}
          edges={edges}
          selectedClaimId={selectedClaimId}
          highlightedArxivId={highlightedArxivId}
          loading={graphLoading}
          onSelectClaim={(claimId, edge) => void handleSelectClaim(claimId, edge)}
        />
        <ClaimCard
          detail={claimDetail}
          selectedEdge={selectedEdge}
          loading={claimLoading}
          error={claimError}
          onSelectClaimId={(cid) => void handleSelectClaim(cid)}
        />
      </div>

      {/* GraphRAG Chat Panel */}
      <section
        style={{
          background: "var(--cg-surface)",
          border: "1px solid var(--cg-border)",
          borderRadius: "var(--cg-radius)",
          padding: "1.1rem 1.25rem",
          display: "grid",
          gap: "0.75rem",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
          <div>
            <strong style={{ fontSize: "1rem" }}>Ask the Claim Graph (Multi-Hop GraphRAG)</strong>
            <div style={{ fontSize: "0.8rem", color: "var(--cg-ink-muted)" }}>
              Hybrid pgvector + BM25 anchor retrieval with Neo4j Cypher expansion and citation verification.
            </div>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
            {SAMPLE_QUESTIONS.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => void handleRunQuery(sample)}
                disabled={isStreaming}
                style={{
                  padding: "0.25rem 0.55rem",
                  fontSize: "0.74rem",
                  borderRadius: "999px",
                  border: "1px solid var(--cg-border)",
                  background: "var(--cg-surface-muted)",
                  cursor: "pointer",
                }}
              >
                {sample}
              </button>
            ))}
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleRunQuery();
          }}
          style={{ display: "flex", gap: "0.6rem" }}
        >
          <input
            type="text"
            placeholder="Ask a research question across quantization claims (e.g., Compare GPTQ and AWQ on WikiText2)…"
            value={queryInput}
            onChange={(e) => setQueryInput(e.target.value)}
            style={{ ...inputStyle, flex: 1, padding: "0.6rem 0.8rem" }}
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={() => abortRef.current?.abort()}
              style={{ ...secondaryBtnStyle, borderColor: "var(--cg-contradicts)", color: "var(--cg-contradicts)" }}
            >
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!queryInput.trim()} style={primaryBtnStyle}>
              Ask GraphRAG
            </button>
          )}
        </form>

        {chatError && <div style={errorBannerStyle}>{chatError}</div>}

        {(answerText || isStreaming) && (
          <div
            style={{
              padding: "0.9rem 1rem",
              background: "var(--cg-bg)",
              border: "1px solid var(--cg-border)",
              borderRadius: "var(--cg-radius)",
              lineHeight: 1.6,
              fontSize: "0.92rem",
              whiteSpace: "pre-wrap",
            }}
          >
            {answerText ? (
              <CitationText text={answerText} onCitationClick={handleCitationBadgeClick} />
            ) : (
              <span style={{ color: "var(--cg-ink-muted)" }}>
                Retrieving anchors and traversing Neo4j evidence…
              </span>
            )}
          </div>
        )}
      </section>

      <TraceDrawer trace={traceState} />
    </div>
  );
}

const inputStyle: React.CSSProperties = {
  padding: "0.48rem 0.7rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontSize: "0.86rem",
  fontFamily: "var(--cg-font-sans)",
};

const primaryBtnStyle: React.CSSProperties = {
  padding: "0.5rem 0.95rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-ink)",
  background: "var(--cg-ink)",
  color: "var(--cg-surface)",
  fontWeight: 600,
  fontSize: "0.85rem",
  cursor: "pointer",
};

const secondaryBtnStyle: React.CSSProperties = {
  padding: "0.5rem 0.85rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontWeight: 500,
  fontSize: "0.85rem",
  cursor: "pointer",
};

const errorBannerStyle: React.CSSProperties = {
  padding: "0.65rem 0.85rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-contradicts)",
  background: "rgba(185, 28, 28, 0.06)",
  color: "var(--cg-contradicts)",
  fontSize: "0.85rem",
};
