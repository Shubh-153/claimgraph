import type { ClaimDetailResponse, GraphEdge } from "../api/client";
import { buildArxivAbsUrl, buildArxivPdfUrl, edgeToneColor } from "./CitationText";

interface ClaimCardProps {
  detail: ClaimDetailResponse | null;
  selectedEdge?: GraphEdge | null;
  loading?: boolean;
  error?: string | null;
  onSelectClaimId?: (claimId: string) => void;
}

function formatItemLabel(item: { canonical_name?: string; name?: string } | string): string {
  if (typeof item === "string") return item;
  return item.canonical_name || item.name || "Unknown";
}

export function ClaimCard({
  detail,
  selectedEdge,
  loading = false,
  error = null,
  onSelectClaimId,
}: ClaimCardProps) {
  const arxivId = detail?.paper?.arxiv_id;
  const pdfUrl = buildArxivPdfUrl(arxivId);
  const absUrl = buildArxivAbsUrl(arxivId);
  const settingsObj =
    (detail?.conditions?.settings as Record<string, unknown> | undefined) ?? detail?.conditions ?? {};

  const conditionEntries = Object.entries(settingsObj).filter(
    ([key, val]) =>
      key !== "methods" &&
      key !== "datasets" &&
      key !== "metrics" &&
      val !== null &&
      val !== undefined &&
      val !== "" &&
      !(Array.isArray(val) && val.length === 0),
  );

  return (
    <aside
      style={{
        background: "var(--cg-surface)",
        border: "1px solid var(--cg-border)",
        borderRadius: "var(--cg-radius)",
        padding: "1.15rem 1.25rem",
        display: "flex",
        flexDirection: "column",
        gap: "0.85rem",
        maxHeight: "585px",
        overflowY: "auto",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <strong style={{ fontSize: "1rem" }}>Evidence Inspector</strong>
        {arxivId && (
          <span
            style={{
              fontFamily: "var(--cg-font-mono)",
              fontSize: "0.75rem",
              padding: "0.15rem 0.45rem",
              background: "var(--cg-surface-muted)",
              borderRadius: "4px",
              border: "1px solid var(--cg-border)",
            }}
          >
            arXiv:{arxivId}
          </span>
        )}
      </div>

      {loading && (
        <p style={{ color: "var(--cg-ink-muted)", fontSize: "0.875rem", margin: 0 }}>
          Loading Neo4j edges and PostgreSQL verbatim chunk…
        </p>
      )}

      {error && (
        <p style={{ color: "var(--cg-contradicts)", fontSize: "0.85rem", margin: 0 }}>{error}</p>
      )}

      {!loading && !detail && !error && (
        <p style={{ color: "var(--cg-ink-muted)", fontSize: "0.875rem", margin: 0 }}>
          Click any Paper, Claim, Method, Dataset node or colored edge on the canvas to inspect
          verbatim paper chunks, experimental conditions, and cross-paper contradictions.
        </p>
      )}

      {!loading && detail && (
        <>
          <div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", marginBottom: "0.5rem" }}>
              <span style={metaTagStyle}>{detail.claim.claim_type || "claim"}</span>
              <span style={metaTagStyle}>{detail.claim.section_ref || "Unspecified Section"}</span>
              {detail.claim.quantitative_value && (
                <span style={{ ...metaTagStyle, color: "var(--cg-accent)", borderColor: "var(--cg-accent)" }}>
                  {detail.claim.quantitative_value}
                </span>
              )}
            </div>
            <p style={{ margin: 0, lineHeight: 1.5, fontSize: "0.94rem", fontWeight: 500 }}>
              {detail.claim.statement || "No claim statement recorded."}
            </p>
          </div>

          {detail.paper?.title && (
            <div
              style={{
                padding: "0.6rem 0.75rem",
                background: "var(--cg-bg)",
                border: "1px solid var(--cg-border)",
                borderRadius: "var(--cg-radius)",
                fontSize: "0.82rem",
              }}
            >
              <div style={{ fontWeight: 600 }}>{detail.paper.title}</div>
              <div style={{ display: "flex", gap: "0.75rem", marginTop: "0.35rem", flexWrap: "wrap" }}>
                {pdfUrl && (
                  <a
                    href={pdfUrl}
                    target="_blank"
                    rel="noreferrer"
                    style={{ color: "var(--cg-accent)", fontWeight: 600, textDecoration: "none" }}
                  >
                    Open arXiv PDF ↗
                  </a>
                )}
                {absUrl && (
                  <a
                    href={absUrl}
                    target="_blank"
                    rel="noreferrer"
                    style={{ color: "var(--cg-ink-muted)", textDecoration: "none" }}
                  >
                    Abstract ↗
                  </a>
                )}
                {!pdfUrl && detail.pdf_url && (
                  <span style={{ color: "var(--cg-ink-muted)", fontFamily: "var(--cg-font-mono)", fontSize: "0.75rem" }}>
                    Stored: {detail.paper.s3_key || detail.pdf_url}
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Selected edge highlight */}
          {selectedEdge?.data?.condition_delta && (
            <div
              style={{
                padding: "0.65rem 0.75rem",
                borderRadius: "var(--cg-radius)",
                border: `1px solid ${edgeToneColor(selectedEdge.label || selectedEdge.data?.label)}`,
                background: "var(--cg-surface-muted)",
                fontSize: "0.82rem",
              }}
            >
              <strong style={{ color: edgeToneColor(selectedEdge.label || selectedEdge.data?.label) }}>
                {selectedEdge.label || selectedEdge.data?.label} — Condition Delta
              </strong>
              <p style={{ margin: "0.3rem 0 0", fontFamily: "var(--cg-font-mono)", fontSize: "0.78rem" }}>
                {String(selectedEdge.data.condition_delta)}
              </p>
              {selectedEdge.data.explanation && (
                <p style={{ margin: "0.3rem 0 0", color: "var(--cg-ink-muted)" }}>
                  {String(selectedEdge.data.explanation)}
                </p>
              )}
            </div>
          )}

          {/* Entities & Conditions */}
          {(detail.methods.length > 0 || detail.evaluations.length > 0 || detail.metrics.length > 0) && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
              {detail.methods.map((m, i) => (
                <span key={`m-${i}`} style={{ ...pillStyle, borderColor: "var(--cg-accent)", color: "var(--cg-accent)" }}>
                  Method: {formatItemLabel(m)}
                </span>
              ))}
              {detail.evaluations.map((ev, i) => (
                <span key={`d-${i}`} style={{ ...pillStyle, borderColor: "var(--cg-nuance)", color: "var(--cg-nuance)" }}>
                  Dataset: {ev.dataset?.canonical_name || ev.dataset?.name || "Dataset"}
                  {ev.score ? ` (${ev.score})` : ""}
                </span>
              ))}
              {detail.metrics.map((met, i) => (
                <span key={`met-${i}`} style={pillStyle}>
                  Metric: {formatItemLabel(met)}
                </span>
              ))}
            </div>
          )}

          {conditionEntries.length > 0 && (
            <div>
              <div style={sectionLabelStyle}>Experimental Conditions</div>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))",
                  gap: "0.4rem",
                }}
              >
                {conditionEntries.map(([k, v]) => (
                  <div
                    key={k}
                    style={{
                      padding: "0.4rem 0.55rem",
                      background: "var(--cg-bg)",
                      border: "1px solid var(--cg-border)",
                      borderRadius: "6px",
                      fontSize: "0.76rem",
                    }}
                  >
                    <div style={{ color: "var(--cg-ink-muted)", fontFamily: "var(--cg-font-mono)" }}>
                      {k}
                    </div>
                    <div style={{ fontWeight: 600 }}>
                      {typeof v === "object" ? JSON.stringify(v) : String(v)}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Verbatim Source Chunk */}
          {(detail.chunk?.content || detail.claim.verbatim_span) && (
            <div>
              <div style={sectionLabelStyle}>Verbatim Source Evidence</div>
              <blockquote
                style={{
                  margin: 0,
                  padding: "0.7rem 0.85rem",
                  background: "var(--cg-surface-muted)",
                  borderLeft: "3px solid var(--cg-ink)",
                  borderRadius: "0 var(--cg-radius) var(--cg-radius) 0",
                  fontSize: "0.8rem",
                  lineHeight: 1.5,
                  whiteSpace: "pre-wrap",
                  maxHeight: "180px",
                  overflowY: "auto",
                }}
              >
                {detail.chunk?.content || detail.claim.verbatim_span}
              </blockquote>
            </div>
          )}

          {/* Connected Edges / Condition Deltas */}
          {detail.edges.length > 0 && (
            <div>
              <div style={sectionLabelStyle}>
                Connected Graph Relations ({detail.edges.length})
              </div>
              <div style={{ display: "grid", gap: "0.5rem" }}>
                {detail.edges.map((edge, idx) => {
                  const color = edgeToneColor(edge.label || edge.edge_type);
                  return (
                    <div
                      key={`${edge.other_claim_id}-${idx}`}
                      style={{
                        padding: "0.6rem 0.75rem",
                        border: "1px solid var(--cg-border)",
                        borderLeft: `3px solid ${color}`,
                        borderRadius: "var(--cg-radius)",
                        background: "var(--cg-bg)",
                        fontSize: "0.8rem",
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
                        <span style={{ color, fontWeight: 700, fontFamily: "var(--cg-font-mono)", fontSize: "0.72rem" }}>
                          {edge.label || edge.edge_type} ({edge.direction})
                        </span>
                        {edge.other_arxiv_id && (
                          <span style={{ color: "var(--cg-ink-muted)", fontFamily: "var(--cg-font-mono)", fontSize: "0.72rem" }}>
                            arXiv:{edge.other_arxiv_id}
                          </span>
                        )}
                      </div>
                      <p style={{ margin: "0.3rem 0", lineHeight: 1.4 }}>{edge.other_statement}</p>
                      {edge.condition_delta && (
                        <div style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.73rem", color: "var(--cg-nuance)" }}>
                          Δ {edge.condition_delta}
                        </div>
                      )}
                      {edge.explanation && (
                        <div style={{ color: "var(--cg-ink-muted)", fontSize: "0.76rem", marginTop: "0.2rem" }}>
                          {edge.explanation}
                        </div>
                      )}
                      {onSelectClaimId && (
                        <button
                          type="button"
                          onClick={() => onSelectClaimId(edge.other_claim_id)}
                          style={{
                            marginTop: "0.35rem",
                            padding: "0.2rem 0.5rem",
                            fontSize: "0.72rem",
                            borderRadius: "4px",
                            border: "1px solid var(--cg-border)",
                            background: "var(--cg-surface)",
                            cursor: "pointer",
                          }}
                        >
                          Inspect Linked Claim →
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </>
      )}
    </aside>
  );
}

const metaTagStyle: React.CSSProperties = {
  padding: "0.15rem 0.48rem",
  borderRadius: "4px",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface-muted)",
  fontSize: "0.72rem",
  fontFamily: "var(--cg-font-mono)",
  fontWeight: 600,
};

const pillStyle: React.CSSProperties = {
  padding: "0.16rem 0.5rem",
  borderRadius: "999px",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  fontSize: "0.73rem",
  fontWeight: 500,
};

const sectionLabelStyle: React.CSSProperties = {
  fontSize: "0.74rem",
  fontWeight: 700,
  textTransform: "uppercase",
  letterSpacing: "0.04em",
  color: "var(--cg-ink-muted)",
  marginBottom: "0.35rem",
};
