import type { ReactNode } from "react";

const CITATION_REGEX = /\[arXiv:([^,\]]+)(?:,\s*([^\]]+))?\]/g;

interface CitationTextProps {
  text: string;
  onCitationClick?: (arxivId: string, sectionRef?: string) => void;
}

export function CitationText({ text, onCitationClick }: CitationTextProps) {
  const parts: ReactNode[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(CITATION_REGEX)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      parts.push(text.slice(lastIndex, start));
    }
    const arxivId = match[1].trim();
    const sectionRef = match[2]?.trim();
    const fullLabel = match[0];

    parts.push(
      <button
        key={`${arxivId}-${start}`}
        type="button"
        onClick={() => onCitationClick?.(arxivId, sectionRef)}
        title={`Highlight nodes for arXiv:${arxivId}`}
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: "0.2rem",
          margin: "0 0.15rem",
          padding: "0.08rem 0.42rem",
          borderRadius: "999px",
          border: "1px solid var(--cg-accent)",
          background: "rgba(29, 78, 216, 0.08)",
          color: "var(--cg-accent)",
          fontFamily: "var(--cg-font-mono)",
          fontSize: "0.75rem",
          fontWeight: 600,
          cursor: "pointer",
          verticalAlign: "baseline",
        }}
      >
        {fullLabel}
      </button>,
    );
    lastIndex = start + fullLabel.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return <>{parts}</>;
}

export function edgeToneColor(label?: string | null): string {
  const upper = (label ?? "").toUpperCase();
  if (upper === "SUPPORTS") return "var(--cg-supports)";
  if (upper === "CONDITIONAL_NUANCE") return "var(--cg-nuance)";
  if (upper === "CONTRADICTS") return "var(--cg-contradicts)";
  return "var(--cg-ink-muted)";
}

export function buildArxivPdfUrl(arxivId?: string | null): string | null {
  if (!arxivId) return null;
  const cleaned = arxivId.trim();
  if (!cleaned || cleaned.startsWith("upload-") || cleaned.startsWith("demo-")) {
    return null;
  }
  return `https://arxiv.org/pdf/${encodeURIComponent(cleaned)}.pdf`;
}

export function buildArxivAbsUrl(arxivId?: string | null): string | null {
  if (!arxivId) return null;
  const cleaned = arxivId.trim();
  if (!cleaned || cleaned.startsWith("upload-") || cleaned.startsWith("demo-")) {
    return null;
  }
  return `https://arxiv.org/abs/${encodeURIComponent(cleaned)}`;
}
