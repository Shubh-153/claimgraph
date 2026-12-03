import { useState } from "react";
import type { TraceDrawerState } from "../api/client";

interface TraceDrawerProps {
  trace: TraceDrawerState;
  defaultOpen?: boolean;
}

function modelBadgeTone(model?: string): { bg: string; color: string; border: string } {
  const name = (model || "").toLowerCase();
  if (name.includes("flash-lite")) {
    return {
      bg: "rgba(21, 128, 61, 0.08)",
      color: "var(--cg-supports)",
      border: "var(--cg-supports)",
    };
  }
  if (name.includes("3.8-flash") || name.includes("flash")) {
    return {
      bg: "rgba(180, 83, 9, 0.08)",
      color: "var(--cg-nuance)",
      border: "var(--cg-nuance)",
    };
  }
  return {
    bg: "rgba(29, 78, 216, 0.08)",
    color: "var(--cg-accent)",
    border: "var(--cg-accent)",
  };
}

export function TraceDrawer({ trace, defaultOpen = false }: TraceDrawerProps) {
  const [open, setOpen] = useState(defaultOpen);

  const uniqueModels = Array.from(
    new Set(
      trace.geminiCalls
        .map((c) => c.model)
        .concat(trace.steps.map((s) => s.model))
        .filter((m): m is string => Boolean(m)),
    ),
  );

  const totalTokens =
    trace.telemetry.total_tokens ??
    trace.geminiCalls.reduce(
      (acc, c) =>
        acc + (c.prompt_tokens ?? 0) + (c.completion_tokens ?? 0) + (c.thoughts_tokens ?? 0),
      0,
    );
  const totalLatencyMs =
    trace.telemetry.total_latency_ms ??
    trace.geminiCalls.reduce((acc, c) => acc + (c.latency_ms ?? 0), 0);

  return (
    <section
      style={{
        background: "var(--cg-surface)",
        border: "1px solid var(--cg-border)",
        borderRadius: "var(--cg-radius)",
        overflow: "hidden",
      }}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        style={{
          width: "100%",
          padding: "0.8rem 1.15rem",
          background: "var(--cg-surface)",
          border: "none",
          borderBottom: open ? "1px solid var(--cg-border)" : "none",
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          cursor: "pointer",
          textAlign: "left",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
          <strong style={{ fontSize: "0.92rem", color: "var(--cg-ink)" }}>
            {open ? "▾" : "▸"} Gemini Reasoning Trace
          </strong>
          <span style={{ fontSize: "0.76rem", color: "var(--cg-ink-muted)", fontFamily: "var(--cg-font-mono)" }}>
            [{trace.source}]
          </span>
          {trace.isStreaming && (
            <span
              style={{
                padding: "0.12rem 0.5rem",
                borderRadius: "999px",
                background: "rgba(29, 78, 216, 0.1)",
                color: "var(--cg-accent)",
                fontSize: "0.72rem",
                fontWeight: 600,
              }}
            >
              Streaming…
            </span>
          )}
          {uniqueModels.map((model) => {
            const tone = modelBadgeTone(model);
            return (
              <span
                key={model}
                style={{
                  padding: "0.12rem 0.5rem",
                  borderRadius: "999px",
                  border: `1px solid ${tone.border}`,
                  background: tone.bg,
                  color: tone.color,
                  fontFamily: "var(--cg-font-mono)",
                  fontSize: "0.72rem",
                  fontWeight: 600,
                }}
              >
                {model}
              </span>
            );
          })}
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.85rem",
            fontFamily: "var(--cg-font-mono)",
            fontSize: "0.75rem",
            color: "var(--cg-ink-muted)",
            flexWrap: "wrap",
          }}
        >
          <span>
            Verified:{" "}
            <strong style={{ color: "var(--cg-supports)" }}>
              {trace.grounding.verifiedCitations.length}
            </strong>
          </span>
          <span>
            Dropped:{" "}
            <strong
              style={{
                color:
                  trace.grounding.droppedSentences > 0
                    ? "var(--cg-nuance)"
                    : "var(--cg-ink)",
              }}
            >
              {trace.grounding.droppedSentences}
            </strong>
          </span>
          <span>
            Tokens: <strong style={{ color: "var(--cg-ink)" }}>{totalTokens}</strong>
          </span>
          <span>
            Latency:{" "}
            <strong style={{ color: "var(--cg-ink)" }}>{Math.round(totalLatencyMs)} ms</strong>
          </span>
        </div>
      </button>

      {open && (
        <div
          style={{
            padding: "1rem 1.15rem",
            background: "var(--cg-bg)",
            display: "grid",
            gap: "0.9rem",
          }}
        >
          {trace.steps.length === 0 && trace.geminiCalls.length === 0 ? (
            <p style={{ margin: 0, color: "var(--cg-ink-muted)", fontSize: "0.84rem" }}>
              Run a GraphRAG query, gap discovery, or Reviewer #2 audit to inspect live model
              routing, Cypher tool calls, grounding guard metrics, and token latency telemetry.
            </p>
          ) : (
            <>
              {trace.steps.length > 0 && (
                <div>
                  <div style={traceHeaderStyle}>Tool & Routing Timeline</div>
                  <div style={{ display: "grid", gap: "0.35rem" }}>
                    {trace.steps.map((step, idx) => (
                      <div
                        key={`${step.type}-${step.name}-${idx}`}
                        style={{
                          padding: "0.45rem 0.65rem",
                          background: "var(--cg-surface)",
                          border: "1px solid var(--cg-border)",
                          borderRadius: "6px",
                          fontFamily: "var(--cg-font-mono)",
                          fontSize: "0.76rem",
                          display: "flex",
                          justifyContent: "space-between",
                          gap: "0.75rem",
                          flexWrap: "wrap",
                        }}
                      >
                        <span>
                          <strong style={{ color: step.type === "error" ? "var(--cg-contradicts)" : "var(--cg-accent)" }}>
                            [{step.type}]
                          </strong>{" "}
                          <strong>{step.name}</strong> {step.detail || ""}
                        </span>
                        {step.count !== undefined && (
                          <span style={{ color: "var(--cg-ink-muted)" }}>hits={step.count}</span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {trace.geminiCalls.length > 0 && (
                <div>
                  <div style={traceHeaderStyle}>Gemini Model Routing & Token Telemetry</div>
                  <div style={{ overflowX: "auto" }}>
                    <table
                      style={{
                        width: "100%",
                        borderCollapse: "collapse",
                        fontFamily: "var(--cg-font-mono)",
                        fontSize: "0.75rem",
                        background: "var(--cg-surface)",
                        border: "1px solid var(--cg-border)",
                      }}
                    >
                      <thead>
                        <tr style={{ background: "var(--cg-surface-muted)", textAlign: "left" }}>
                          <th style={thStyle}>Stage</th>
                          <th style={thStyle}>Key Slot</th>
                          <th style={thStyle}>Model</th>
                          <th style={thStyle}>Fallback</th>
                          <th style={thStyle}>Status</th>
                          <th style={thStyle}>Prompt</th>
                          <th style={thStyle}>Output</th>
                          <th style={thStyle}>Thinking</th>
                          <th style={thStyle}>Latency</th>
                        </tr>
                      </thead>
                      <tbody>
                        {trace.geminiCalls.map((call, idx) => (
                          <tr key={`${call.stage}-${idx}`} style={{ borderTop: "1px solid var(--cg-border)" }}>
                            <td style={tdStyle}>{call.stage || "—"}</td>
                            <td style={tdStyle}>{call.key_slot || "key#1"}</td>
                            <td style={tdStyle}>{call.model || "—"}</td>
                            <td style={tdStyle}>{call.fallback_from || "—"}</td>
                            <td
                              style={{
                                ...tdStyle,
                                color:
                                  call.status === "ok"
                                    ? "var(--cg-supports)"
                                    : "var(--cg-contradicts)",
                                fontWeight: 600,
                              }}
                            >
                              {call.status || "ok"}
                            </td>
                            <td style={tdStyle}>{call.prompt_tokens ?? 0}</td>
                            <td style={tdStyle}>{call.completion_tokens ?? 0}</td>
                            <td style={tdStyle}>{call.thoughts_tokens ?? 0}</td>
                            <td style={tdStyle}>{Math.round(call.latency_ms ?? 0)} ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}

const traceHeaderStyle: React.CSSProperties = {
  fontSize: "0.74rem",
  fontWeight: 700,
  textTransform: "uppercase",
  letterSpacing: "0.04em",
  color: "var(--cg-ink-muted)",
  marginBottom: "0.35rem",
};

const thStyle: React.CSSProperties = {
  padding: "0.4rem 0.55rem",
  borderBottom: "1px solid var(--cg-border)",
};

const tdStyle: React.CSSProperties = {
  padding: "0.4rem 0.55rem",
};
