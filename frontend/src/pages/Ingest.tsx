import { useEffect, useRef, useState } from "react";
import {
  subscribeJobEvents,
  uploadPaper,
  type IngestStage,
  type JobEvent,
} from "../api/client";

interface IngestProps {
  onOpenInExplorer?: (arxivId: string) => void;
}

const PIPELINE_STAGES: Array<{ id: IngestStage; label: string; desc: string }> = [
  { id: "stored", label: "Stored", desc: "Uploaded PDF to S3/local storage & queued job" },
  { id: "extracted", label: "Extracted", desc: "Multimodal Gemini claim & chunk extraction" },
  { id: "resolved", label: "Resolved", desc: "Entity canonicalization & pgvector indexing" },
  { id: "classified", label: "Classified", desc: "Cross-paper contradiction & nuance analysis" },
  { id: "inserted", label: "Inserted", desc: "Neo4j Claim/Method/Dataset graph merge" },
];

export function Ingest({ onOpenInExplorer }: IngestProps) {
  const [file, setFile] = useState<File | null>(null);
  const [arxivIdInput, setArxivIdInput] = useState("");
  const [titleInput, setTitleInput] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [jobId, setJobId] = useState<string | null>(null);
  const [activeArxivId, setActiveArxivId] = useState<string | null>(null);
  const [currentStage, setCurrentStage] = useState<string>("stored");
  const [jobStatus, setJobStatus] = useState<string>("idle");
  const [eventsLog, setEventsLog] = useState<JobEvent[]>([]);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleUpload = async () => {
    if (!file) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setUploading(true);
    setError(null);
    setEventsLog([]);
    setCurrentStage("stored");
    setJobStatus("queued");

    try {
      const accepted = await uploadPaper(file, {
        arxiv_id: arxivIdInput.trim() || undefined,
        title: titleInput.trim() || undefined,
      });
      setJobId(accepted.job_id);
      setActiveArxivId(accepted.arxiv_id);
      setJobStatus(accepted.status);
      setUploading(false);

      await subscribeJobEvents(
        accepted.job_id,
        (event) => {
          setCurrentStage(event.stage);
          setJobStatus(event.status);
          if (event.arxiv_id) setActiveArxivId(event.arxiv_id);
          setEventsLog((prev) => [...prev, event]);
          if (event.status === "failed" && event.detail?.error) {
            setError(String(event.detail.error));
          }
        },
        controller.signal,
      );
    } catch (err) {
      setUploading(false);
      if ((err as Error).name !== "AbortError") {
        setError(err instanceof Error ? err.message : "PDF upload or SSE stream failed.");
      }
    }
  };

  const activeStageIndex = PIPELINE_STAGES.findIndex((s) => s.id === currentStage);
  const isCompleted = jobStatus === "completed";

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <section style={cardStyle}>
        <h2 style={{ margin: 0, fontSize: "1.15rem" }}>Live PDF Ingestion & Knowledge Graph Merge</h2>
        <p style={{ color: "var(--cg-ink-muted)", margin: "0.3rem 0 1rem", fontSize: "0.875rem" }}>
          Drop an arXiv PDF to upload to S3, extract grounded claims via Gemini, resolve entities,
          classify cross-paper contradictions, and stream all 5 Celery stages in real time.
        </p>

        {/* Dropzone */}
        <label
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) setFile(dropped);
          }}
          style={{
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: "0.4rem",
            padding: "2rem 1rem",
            borderRadius: "var(--cg-radius)",
            border: `2px dashed ${dragActive ? "var(--cg-accent)" : "var(--cg-border)"}`,
            background: dragActive ? "rgba(29, 78, 216, 0.05)" : "var(--cg-bg)",
            cursor: "pointer",
            textAlign: "center",
          }}
        >
          <input
            type="file"
            accept=".pdf,application/pdf"
            style={{ display: "none" }}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <strong style={{ fontSize: "0.95rem" }}>
            {file ? `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)` : "Drag & drop a research PDF here, or click to browse"}
          </strong>
          <span style={{ color: "var(--cg-ink-muted)", fontSize: "0.78rem" }}>
            Validated for %PDF- header · Max 25 MB
          </span>
        </label>

        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem", marginTop: "0.85rem" }}>
          <input
            type="text"
            placeholder="Optional arXiv ID (auto-derived if blank)"
            value={arxivIdInput}
            onChange={(e) => setArxivIdInput(e.target.value)}
            style={{ ...inputStyle, flex: "1 1 200px" }}
          />
          <input
            type="text"
            placeholder="Optional paper title override"
            value={titleInput}
            onChange={(e) => setTitleInput(e.target.value)}
            style={{ ...inputStyle, flex: "2 1 260px" }}
          />
          <button
            type="button"
            disabled={!file || uploading || jobStatus === "running"}
            onClick={() => void handleUpload()}
            style={primaryBtnStyle}
          >
            {uploading ? "Uploading PDF…" : "Upload & Start Pipeline"}
          </button>
        </div>

        {error && <div style={errorStyle}>{error}</div>}
      </section>

      {jobId && (
        <section style={cardStyle}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "1rem" }}>
            <div>
              <strong style={{ fontSize: "1rem" }}>
                5-Stage Ingestion Stepper — arXiv:{activeArxivId}
              </strong>
              <div style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.75rem", color: "var(--cg-ink-muted)" }}>
                job_id={jobId} · status={jobStatus}
              </div>
            </div>

            {isCompleted && activeArxivId && onOpenInExplorer && (
              <button
                type="button"
                onClick={() => onOpenInExplorer(activeArxivId)}
                style={{
                  ...primaryBtnStyle,
                  background: "var(--cg-supports)",
                  borderColor: "var(--cg-supports)",
                }}
              >
                Open Paper in Explorer →
              </button>
            )}
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
              gap: "0.65rem",
            }}
          >
            {PIPELINE_STAGES.map((stage, idx) => {
              const reached =
                isCompleted ||
                (activeStageIndex >= 0 && idx < activeStageIndex) ||
                (activeStageIndex === idx && jobStatus !== "failed");
              const isCurrent = activeStageIndex === idx && !isCompleted;
              const isFailedHere = activeStageIndex === idx && jobStatus === "failed";

              const borderColor = isFailedHere
                ? "var(--cg-contradicts)"
                : reached
                  ? "var(--cg-supports)"
                  : "var(--cg-border)";

              return (
                <div
                  key={stage.id}
                  style={{
                    padding: "0.7rem 0.8rem",
                    borderRadius: "var(--cg-radius)",
                    border: `1.5px solid ${borderColor}`,
                    background: reached ? "rgba(21, 128, 61, 0.05)" : "var(--cg-bg)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontWeight: 700, fontSize: "0.84rem" }}>
                    <span>
                      {idx + 1}. {stage.label}
                    </span>
                    <span style={{ fontFamily: "var(--cg-font-mono)", fontSize: "0.75rem", color: borderColor }}>
                      {isFailedHere ? "FAILED" : isCompleted || idx < activeStageIndex ? "✓" : isCurrent ? "ACTIVE" : "…"}
                    </span>
                  </div>
                  <div style={{ color: "var(--cg-ink-muted)", fontSize: "0.75rem", marginTop: "0.25rem", lineHeight: 1.35 }}>
                    {stage.desc}
                  </div>
                </div>
              );
            })}
          </div>

          {eventsLog.length > 0 && (
            <div style={{ marginTop: "1rem" }}>
              <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", color: "var(--cg-ink-muted)", marginBottom: "0.35rem" }}>
                SSE Event Stream Log
              </div>
              <div
                style={{
                  maxHeight: "160px",
                  overflowY: "auto",
                  padding: "0.55rem 0.75rem",
                  background: "var(--cg-bg)",
                  border: "1px solid var(--cg-border)",
                  borderRadius: "6px",
                  fontFamily: "var(--cg-font-mono)",
                  fontSize: "0.74rem",
                  display: "grid",
                  gap: "0.25rem",
                }}
              >
                {eventsLog.map((ev, i) => (
                  <div key={`${ev.stage}-${ev.status}-${i}`}>
                    [{ev.timestamp || "now"}] stage=<strong>{ev.stage}</strong> status={ev.status}{" "}
                    {ev.detail && Object.keys(ev.detail).length > 0 ? JSON.stringify(ev.detail) : ""}
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}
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
  padding: "0.5rem 0.75rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontSize: "0.85rem",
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

const errorStyle: React.CSSProperties = {
  marginTop: "0.75rem",
  padding: "0.6rem 0.8rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-contradicts)",
  background: "rgba(185, 28, 28, 0.06)",
  color: "var(--cg-contradicts)",
  fontSize: "0.85rem",
};
