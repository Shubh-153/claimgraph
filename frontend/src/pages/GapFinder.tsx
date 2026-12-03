import { useState } from "react";
import {
  discoverGaps,
  exportArtifact,
  type GapDiscoveryResponse,
  type TraceDrawerState,
} from "../api/client";
import { CitationText } from "../components/CitationText";
import { TraceDrawer } from "../components/TraceDrawer";

interface GapFinderProps {
  onOpenPaperInExplorer?: (arxivId: string) => void;
}

const EMPTY_TRACE: TraceDrawerState = {
  source: "Gap Finder",
  steps: [],
  geminiCalls: [],
  telemetry: {},
  grounding: { verifiedCitations: [], droppedSentences: 0 },
};

function triggerBlobDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function GapFinder({ onOpenPaperInExplorer }: GapFinderProps) {
  const [topic, setTopic] = useState("quantization");
  const [method, setMethod] = useState("");
  const [dataset, setDataset] = useState("");
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState<"markdown" | "bibtex" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [exportNote, setExportNote] = useState<string | null>(null);
  const [result, setResult] = useState<GapDiscoveryResponse | null>(null);

  const handleDiscover = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await discoverGaps({
        topic: topic.trim() || undefined,
        method: method.trim() || undefined,
        dataset: dataset.trim() || undefined,
        limit: 8,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run structural gap discovery.");
    } finally {
      setLoading(false);
    }
  };

  const handleExport = async (kind: "markdown" | "bibtex") => {
    setExporting(kind);
    setError(null);
    setExportNote(null);
    try {
      const res = await exportArtifact(kind, {
        topic: topic.trim() || undefined,
        method: method.trim() || undefined,
        dataset: dataset.trim() || undefined,
      });
      triggerBlobDownload(
        res.filename,
        res.content,
        kind === "markdown" ? "text/markdown;charset=utf-8" : "application/x-bibtex;charset=utf-8",
      );
      setExportNote(`Exported ${res.filename} (${res.paper_count} papers) -> ${res.s3_key}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to export ${kind}.`);
    } finally {
      setExporting(null);
    }
  };

  const traceState: TraceDrawerState = result
    ? {
        source: "Gap Finder",
        steps: [
          {
            type: "tool_result",
            name: "neo4j_unexplored_combinations",
            count: result.structural_holes.length,
            detail: `top_pair=${result.structural_holes[0] ? `${result.structural_holes[0].method} × ${result.structural_holes[0].dataset}` : "none"}`,
          },
          {
            type: "tool_result",
            name: "neo4j_conflict_clusters",
            count: result.conflict_clusters.length,
            detail: `subgraph_nodes=${result.subgraph.nodes.length}`,
          },
        ],
        geminiCalls: result.trace?.records ?? [],
        telemetry: result.trace?.summary ?? {},
        grounding: {
          verifiedCitations: result.grounding?.verified_citations ?? [],
          droppedSentences: result.grounding?.dropped_sentences ?? 0,
        },
      }
    : EMPTY_TRACE;

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <section style={cardStyle}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "0.75rem" }}>
          <div>
            <h2 style={{ margin: 0, fontSize: "1.15rem" }}>Structural-Hole Thesis Gap Finder</h2>
            <p style={{ color: "var(--cg-ink-muted)", margin: "0.3rem 0 0", fontSize: "0.875rem" }}>
              Detects untested Method × Dataset structural holes and high-conflict clusters in Neo4j
              to synthesize defensible, grounded thesis problem statements.
            </p>
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <button
              type="button"
              disabled={exporting !== null}
              onClick={() => void handleExport("markdown")}
              style={secondaryBtnStyle}
            >
              {exporting === "markdown" ? "Exporting…" : "Export Markdown Briefing"}
            </button>
            <button
              type="button"
              disabled={exporting !== null}
              onClick={() => void handleExport("bibtex")}
              style={secondaryBtnStyle}
            >
              {exporting === "bibtex" ? "Exporting…" : "Export BibTeX (.bib)"}
            </button>
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleDiscover();
          }}
          style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem", marginTop: "1rem" }}
        >
          <input
            type="text"
            placeholder="Topic filter (e.g. quantization, KV cache, activation)"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            style={{ ...inputStyle, flex: "2 1 240px" }}
          />
          <input
            type="text"
            placeholder="Method (optional)"
            value={method}
            onChange={(e) => setMethod(e.target.value)}
            style={{ ...inputStyle, flex: "1 1 150px" }}
          />
          <input
            type="text"
            placeholder="Dataset (optional)"
            value={dataset}
            onChange={(e) => setDataset(e.target.value)}
            style={{ ...inputStyle, flex: "1 1 150px" }}
          />
          <button type="submit" disabled={loading} style={primaryBtnStyle}>
            {loading ? "Synthesizing Gaps…" : "Discover Thesis Gaps"}
          </button>
        </form>

        {exportNote && (
          <div
            style={{
              marginTop: "0.75rem",
              padding: "0.55rem 0.75rem",
              borderRadius: "var(--cg-radius)",
              border: "1px solid var(--cg-supports)",
              background: "rgba(21, 128, 61, 0.06)",
              color: "var(--cg-supports)",
              fontSize: "0.82rem",
              fontFamily: "var(--cg-font-mono)",
            }}
          >
            {exportNote}
          </div>
        )}

        {error && (
          <div style={errorStyle}>{error}</div>
        )}
      </section>

      {result && (
        <>
          {/* Synthesized Thesis Proposal Cards */}
          <section style={cardStyle}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.75rem" }}>
              <strong style={{ fontSize: "1rem" }}>
                Synthesized Thesis Proposals ({result.proposals.length})
              </strong>
              <span style={{ fontSize: "0.78rem", color: "var(--cg-ink-muted)", fontFamily: "var(--cg-font-mono)" }}>
                Subgraph: {result.subgraph.nodes.length} nodes · {result.subgraph.edges.length} edges
              </span>
            </div>

            {result.proposals.length === 0 ? (
              <p style={{ color: "var(--cg-ink-muted)", margin: 0 }}>
                No grounded thesis proposals generated for the current filter. Try clearing optional method/dataset filters.
              </p>
            ) : (
              <div style={{ display: "grid", gap: "0.85rem" }}>
                {result.proposals.map((prop, idx) => (
                  <article
                    key={`${prop.title}-${idx}`}
                    style={{
                      padding: "0.95rem 1.05rem",
                      background: "var(--cg-bg)",
                      border: "1px solid var(--cg-border)",
                      borderLeft: "4px solid var(--cg-accent)",
                      borderRadius: "var(--cg-radius)",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.75rem", flexWrap: "wrap" }}>
                      <h3 style={{ margin: 0, fontSize: "1rem" }}>{prop.title}</h3>
                      <span
                        style={{
                          padding: "0.18rem 0.55rem",
                          borderRadius: "999px",
                          background: "var(--cg-surface)",
                          border: "1px solid var(--cg-border)",
                          fontFamily: "var(--cg-font-mono)",
                          fontSize: "0.75rem",
                          fontWeight: 600,
                        }}
                      >
                        {prop.untested_pair}
                      </span>
                    </div>

                    <p style={{ margin: "0.55rem 0", lineHeight: 1.55, fontSize: "0.9rem" }}>
                      <CitationText
                        text={prop.problem_statement}
                        onCitationClick={onOpenPaperInExplorer}
                      />
                    </p>

                    {prop.rationale && (
                      <p style={{ margin: "0 0 0.65rem", color: "var(--cg-ink-muted)", fontSize: "0.84rem", lineHeight: 1.5 }}>
                        <strong>Rationale:</strong>{" "}
                        <CitationText text={prop.rationale} onCitationClick={onOpenPaperInExplorer} />
                      </p>
                    )}

                    <div style={{ display: "flex", flexWrap: "wrap", gap: "0.45rem", fontSize: "0.75rem" }}>
                      {prop.target_dataset && (
                        <span style={{ ...pillStyle, borderColor: "var(--cg-nuance)", color: "var(--cg-nuance)" }}>
                          Target Dataset: {prop.target_dataset}
                        </span>
                      )}
                      {prop.target_metrics.map((m) => (
                        <span key={m} style={pillStyle}>
                          Metric: {m}
                        </span>
                      ))}
                      {prop.starter_baselines.map((b) => (
                        <span key={b} style={{ ...pillStyle, borderColor: "var(--cg-accent)", color: "var(--cg-accent)" }}>
                          Baseline: {b}
                        </span>
                      ))}
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>

          {/* Raw Graph Evidence: Unexplored Holes & High-Conflict Clusters */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "1rem" }}>
            <section style={cardStyle}>
              <strong style={{ fontSize: "0.96rem" }}>
                Unexplored Method × Dataset Pairs ({result.structural_holes.length})
              </strong>
              <div style={{ display: "grid", gap: "0.45rem", marginTop: "0.65rem" }}>
                {result.structural_holes.map((hole, i) => (
                  <div
                    key={`${hole.method}-${hole.dataset}-${i}`}
                    style={{
                      padding: "0.55rem 0.7rem",
                      background: "var(--cg-bg)",
                      border: "1px solid var(--cg-border)",
                      borderRadius: "6px",
                      fontSize: "0.82rem",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                      <span>{hole.method} × {hole.dataset}</span>
                      <span style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.74rem", color: "var(--cg-accent)" }}>
                        score={hole.centrality_score}
                      </span>
                    </div>
                    <div style={{ color: "var(--cg-ink-muted)", fontSize: "0.75rem", marginTop: "0.2rem" }}>
                      Metrics: {hole.known_metrics?.join(", ") || "N/A"}
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section style={cardStyle}>
              <strong style={{ fontSize: "0.96rem" }}>
                High-Conflict & Limitation Clusters ({result.conflict_clusters.length})
              </strong>
              <div style={{ display: "grid", gap: "0.45rem", marginTop: "0.65rem" }}>
                {result.conflict_clusters.map((cluster, i) => (
                  <div
                    key={`${cluster.method}-${cluster.dataset}-${i}`}
                    style={{
                      padding: "0.55rem 0.7rem",
                      background: "var(--cg-bg)",
                      border: "1px solid var(--cg-border)",
                      borderLeft: "3px solid var(--cg-contradicts)",
                      borderRadius: "6px",
                      fontSize: "0.82rem",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                      <span>{cluster.method} on {cluster.dataset}</span>
                      <span style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.74rem", color: "var(--cg-contradicts)" }}>
                        {cluster.contradiction_count} conflicts · {cluster.limitation_count} limits
                      </span>
                    </div>
                    <div style={{ color: "var(--cg-ink-muted)", fontSize: "0.75rem", marginTop: "0.2rem" }}>
                      Metrics: {cluster.metrics?.join(", ") || "N/A"}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          </div>
        </>
      )}

      <TraceDrawer trace={traceState} />
    </div>
  );
}

const cardStyle: React.CSSProperties = {
  background: "var(--cg-surface)",
  border: "1px solid var(--cg-border)",
  borderRadius: "var(--cg-radius)",
  padding: "1.15rem 1.25rem",
};

const inputStyle: React.CSSProperties = {
  padding: "0.52rem 0.75rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontSize: "0.87rem",
  fontFamily: "var(--cg-font-sans)",
};

const primaryBtnStyle: React.CSSProperties = {
  padding: "0.52rem 1rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-ink)",
  background: "var(--cg-ink)",
  color: "var(--cg-surface)",
  fontWeight: 600,
  fontSize: "0.86rem",
  cursor: "pointer",
};

const secondaryBtnStyle: React.CSSProperties = {
  padding: "0.48rem 0.85rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontWeight: 500,
  fontSize: "0.82rem",
  cursor: "pointer",
};

const pillStyle: React.CSSProperties = {
  padding: "0.14rem 0.5rem",
  borderRadius: "999px",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  fontWeight: 500,
};

const errorStyle: React.CSSProperties = {
  marginTop: "0.75rem",
  padding: "0.6rem 0.8rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-contradicts)",
  background: "rgba(185, 28, 28, 0.06)",
  color: "var(--cg-contradicts)",
  fontSize: "0.85rem",
};
