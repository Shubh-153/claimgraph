import { useState } from "react";
import {
  reviewDraft,
  type ReviewAuditResponse,
  type TraceDrawerState,
} from "../api/client";
import { buildArxivAbsUrl, CitationText } from "../components/CitationText";
import { TraceDrawer } from "../components/TraceDrawer";

interface ReviewerProps {
  onOpenPaperInExplorer?: (arxivId: string) => void;
}

const SAMPLE_ABSTRACT =
  "We propose SpinRTN, a 4-bit round-to-nearest weight quantization scheme evaluated on WikiText2 for LLaMA-3-8B, claiming zero perplexity degradation without activation scaling or calibration datasets.";

const EMPTY_TRACE: TraceDrawerState = {
  source: "Reviewer #2",
  steps: [],
  geminiCalls: [],
  telemetry: {},
  grounding: { verifiedCitations: [], droppedSentences: 0 },
};

export function Reviewer({ onOpenPaperInExplorer }: ReviewerProps) {
  const [abstractText, setAbstractText] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedBibtex, setCopiedBibtex] = useState(false);
  const [audit, setAudit] = useState<ReviewAuditResponse | null>(null);

  const handleAudit = async () => {
    if (!selectedFile && !abstractText.trim()) return;
    setLoading(true);
    setError(null);
    setCopiedBibtex(false);
    try {
      const res = await reviewDraft(
        selectedFile ? { file: selectedFile } : { abstract: abstractText.trim() },
      );
      setAudit(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reviewer #2 audit failed.");
    } finally {
      setLoading(false);
    }
  };

  const bibtexBlock = audit?.bibtex_entries?.join("\n\n") ?? "";

  const handleCopyBibtex = async () => {
    if (!bibtexBlock) return;
    try {
      await navigator.clipboard.writeText(bibtexBlock);
      setCopiedBibtex(true);
      setTimeout(() => setCopiedBibtex(false), 2500);
    } catch {
      setError("Clipboard copy failed; select and copy the BibTeX entries manually.");
    }
  };

  const traceState: TraceDrawerState = audit
    ? {
        source: "Reviewer #2",
        steps: [
          {
            type: "tool_result",
            name: "draft_entities",
            detail: `methods=${audit.extracted_entities.methods.join(", ") || "none"} · datasets=${audit.extracted_entities.datasets.join(", ") || "none"}`,
          },
          {
            type: "tool_result",
            name: "neo4j_audit_lookup",
            count: audit.missing_baselines.length + audit.counter_claims.length,
            detail: `missing_baselines=${audit.missing_baselines.length}, counter_claims=${audit.counter_claims.length}`,
          },
        ],
        geminiCalls: audit.trace?.records ?? [],
        telemetry: audit.trace?.summary ?? {},
        grounding: {
          verifiedCitations: (audit.grounding?.verified_arxiv_ids ?? []).map((id) => ({
            arxiv_id: id,
          })),
          droppedSentences: audit.grounding?.dropped_sentences ?? 0,
        },
      }
    : EMPTY_TRACE;

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <section style={cardStyle}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "0.75rem" }}>
          <div>
            <h2 style={{ margin: 0, fontSize: "1.15rem" }}>Reviewer #2 Draft Auditor</h2>
            <p style={{ color: "var(--cg-ink-muted)", margin: "0.3rem 0 0", fontSize: "0.875rem" }}>
              Paste a paper abstract or upload a draft PDF to catch omitted competing baselines,
              conflicting literature claims, and missing BibTeX citations before submission.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setSelectedFile(null);
              setAbstractText(SAMPLE_ABSTRACT);
            }}
            style={secondaryBtnStyle}
          >
            Load Sample Abstract
          </button>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleAudit();
          }}
          style={{ display: "grid", gap: "0.75rem", marginTop: "1rem" }}
        >
          <textarea
            rows={5}
            placeholder="Paste your draft abstract here (or upload a PDF below)…"
            value={abstractText}
            onChange={(e) => setAbstractText(e.target.value)}
            disabled={Boolean(selectedFile)}
            style={{
              width: "100%",
              padding: "0.7rem 0.85rem",
              borderRadius: "var(--cg-radius)",
              border: "1px solid var(--cg-border)",
              background: selectedFile ? "var(--cg-surface-muted)" : "var(--cg-surface)",
              color: "var(--cg-ink)",
              fontFamily: "var(--cg-font-sans)",
              fontSize: "0.9rem",
              resize: "vertical",
            }}
          />

          <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "0.75rem" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
              <label
                style={{
                  ...secondaryBtnStyle,
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "0.4rem",
                }}
              >
                <input
                  type="file"
                  accept=".pdf,application/pdf"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    setSelectedFile(f);
                  }}
                />
                {selectedFile ? `PDF: ${selectedFile.name}` : "Or Upload Draft PDF…"}
              </label>
              {selectedFile && (
                <button
                  type="button"
                  onClick={() => setSelectedFile(null)}
                  style={{ ...secondaryBtnStyle, fontSize: "0.76rem", padding: "0.35rem 0.6rem" }}
                >
                  Clear PDF
                </button>
              )}
            </div>

            <button
              type="submit"
              disabled={loading || (!selectedFile && !abstractText.trim())}
              style={primaryBtnStyle}
            >
              {loading ? "Auditing Against ClaimGraph…" : "Run Reviewer #2 Audit"}
            </button>
          </div>
        </form>

        {error && <div style={errorStyle}>{error}</div>}
      </section>

      {audit && (
        <>
          {/* Summary & Critique Items */}
          <section style={cardStyle}>
            <strong style={{ fontSize: "1rem" }}>Editorial Critique & Verdict</strong>
            <p style={{ margin: "0.55rem 0 0.85rem", lineHeight: 1.55, fontSize: "0.92rem" }}>
              <CitationText text={audit.summary} onCitationClick={onOpenPaperInExplorer} />
            </p>
            {audit.critique_items.length > 0 && (
              <ul style={{ margin: 0, paddingLeft: "1.25rem", display: "grid", gap: "0.45rem", fontSize: "0.88rem" }}>
                {audit.critique_items.map((item, idx) => (
                  <li key={idx} style={{ lineHeight: 1.5 }}>
                    <CitationText text={item} onCitationClick={onOpenPaperInExplorer} />
                  </li>
                ))}
              </ul>
            )}
          </section>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "1rem" }}>
            {/* Missing Baselines */}
            <section style={cardStyle}>
              <strong style={{ fontSize: "0.96rem" }}>
                Missing Competing Baselines ({audit.missing_baselines.length})
              </strong>
              {audit.missing_baselines.length === 0 ? (
                <p style={{ color: "var(--cg-ink-muted)", fontSize: "0.84rem" }}>
                  No omitted baselines flagged on the extracted datasets.
                </p>
              ) : (
                <div style={{ display: "grid", gap: "0.45rem", marginTop: "0.65rem" }}>
                  {audit.missing_baselines.map((b, i) => {
                    const absUrl = buildArxivAbsUrl(b.arxiv_id);
                    return (
                      <div
                        key={`${b.method}-${b.arxiv_id}-${i}`}
                        style={{
                          padding: "0.55rem 0.7rem",
                          background: "var(--cg-bg)",
                          border: "1px solid var(--cg-border)",
                          borderLeft: "3px solid var(--cg-nuance)",
                          borderRadius: "6px",
                          fontSize: "0.83rem",
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                          <span>{b.method} on {b.dataset}</span>
                          {absUrl ? (
                            <a
                              href={absUrl}
                              target="_blank"
                              rel="noreferrer"
                              style={{ color: "var(--cg-accent)", fontFamily: "var(--cg-font-mono)", fontSize: "0.74rem", textDecoration: "none" }}
                            >
                              arXiv:{b.arxiv_id} ↗
                            </a>
                          ) : (
                            <span style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.74rem" }}>{b.arxiv_id}</span>
                          )}
                        </div>
                        {b.reported_metric && (
                          <div style={{ color: "var(--cg-ink-muted)", fontSize: "0.76rem", marginTop: "0.2rem" }}>
                            Reported metric: {b.reported_metric}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            {/* Counter-claims */}
            <section style={cardStyle}>
              <strong style={{ fontSize: "0.96rem" }}>
                Contradicting / Conditional Claims ({audit.counter_claims.length})
              </strong>
              {audit.counter_claims.length === 0 ? (
                <p style={{ color: "var(--cg-ink-muted)", fontSize: "0.84rem" }}>
                  No opposing claims matched the draft entities.
                </p>
              ) : (
                <div style={{ display: "grid", gap: "0.5rem", marginTop: "0.65rem" }}>
                  {audit.counter_claims.map((cc, i) => (
                    <div
                      key={`${cc.arxiv_id}-${i}`}
                      style={{
                        padding: "0.6rem 0.75rem",
                        background: "var(--cg-bg)",
                        border: "1px solid var(--cg-border)",
                        borderLeft: "3px solid var(--cg-contradicts)",
                        borderRadius: "6px",
                        fontSize: "0.82rem",
                      }}
                    >
                      <div style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.74rem", color: "var(--cg-contradicts)", fontWeight: 700 }}>
                        arXiv:{cc.arxiv_id}
                      </div>
                      <p style={{ margin: "0.25rem 0", lineHeight: 1.45 }}>
                        <CitationText text={cc.statement} onCitationClick={onOpenPaperInExplorer} />
                      </p>
                      {cc.condition_delta && (
                        <div style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.73rem", color: "var(--cg-nuance)" }}>
                          Δ {cc.condition_delta}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* Copy BibTeX Panel */}
          <section style={cardStyle}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem", flexWrap: "wrap", gap: "0.5rem" }}>
              <strong style={{ fontSize: "0.96rem" }}>
                Suggested BibTeX Entries ({audit.bibtex_entries.length})
              </strong>
              <button
                type="button"
                disabled={!bibtexBlock}
                onClick={() => void handleCopyBibtex()}
                style={primaryBtnStyle}
              >
                {copiedBibtex ? "Copied BibTeX ✓" : "Copy BibTeX"}
              </button>
            </div>
            <pre
              style={{
                margin: 0,
                padding: "0.8rem 0.95rem",
                background: "var(--cg-bg)",
                border: "1px solid var(--cg-border)",
                borderRadius: "var(--cg-radius)",
                fontFamily: "var(--cg-font-mono)",
                fontSize: "0.76rem",
                overflowX: "auto",
                maxHeight: "260px",
              }}
            >
              {bibtexBlock || "% No matching BibTeX entries generated."}
            </pre>
          </section>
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
  padding: "0.46rem 0.85rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontWeight: 500,
  fontSize: "0.82rem",
  cursor: "pointer",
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
