import { useEffect, useState } from "react";
import { fetchHealth } from "./api/client";
import { Explorer } from "./pages/Explorer";
import { GapFinder } from "./pages/GapFinder";
import { Ingest } from "./pages/Ingest";
import { Reviewer } from "./pages/Reviewer";

type Tab = "explorer" | "gaps" | "reviewer" | "ingest";

const TABS: { id: Tab; label: string }[] = [
  { id: "explorer", label: "Graph Explorer" },
  { id: "gaps", label: "Gap Finder" },
  { id: "reviewer", label: "Reviewer #2" },
  { id: "ingest", label: "Ingest PDF" },
];

export function App() {
  const [activeTab, setActiveTab] = useState<Tab>("explorer");
  const [focusArxivId, setFocusArxivId] = useState<string | null>(null);
  const [healthStatus, setHealthStatus] = useState<"checking" | "ok" | "degraded">("checking");

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (active) setHealthStatus(res.status === "ok" ? "ok" : "degraded");
      })
      .catch(() => {
        if (active) setHealthStatus("degraded");
      });
    return () => {
      active = false;
    };
  }, []);

  const openPaperInExplorer = (arxivId: string) => {
    setFocusArxivId(arxivId);
    setActiveTab("explorer");
  };

  return (
    <div style={{ maxWidth: "1280px", margin: "0 auto", padding: "1.25rem 1.5rem 2rem" }}>
      <header
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "1rem",
          marginBottom: "1.35rem",
          borderBottom: "1px solid var(--cg-border)",
          paddingBottom: "0.95rem",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
            <h1 style={{ margin: 0, fontSize: "1.35rem", letterSpacing: "-0.015em" }}>ClaimGraph</h1>
            <span
              style={{
                padding: "0.14rem 0.5rem",
                borderRadius: "999px",
                border: `1px solid ${
                  healthStatus === "ok"
                    ? "var(--cg-supports)"
                    : healthStatus === "degraded"
                      ? "var(--cg-contradicts)"
                      : "var(--cg-border)"
                }`,
                color:
                  healthStatus === "ok"
                    ? "var(--cg-supports)"
                    : healthStatus === "degraded"
                      ? "var(--cg-contradicts)"
                      : "var(--cg-ink-muted)",
                fontFamily: "var(--cg-font-mono)",
                fontSize: "0.7rem",
                fontWeight: 600,
              }}
            >
              {healthStatus === "ok"
                ? "● API Healthy"
                : healthStatus === "degraded"
                  ? "● Stack Degraded"
                  : "Checking…"}
            </span>
          </div>
          <span style={{ color: "var(--cg-ink-muted)", fontSize: "0.85rem" }}>
            Scientific Claim-Graph Explorer, GraphRAG Copilot & Thesis Gap Finder
          </span>
        </div>

        <nav style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              style={{
                padding: "0.5rem 0.9rem",
                borderRadius: "var(--cg-radius)",
                border: "1px solid var(--cg-border)",
                background: activeTab === tab.id ? "var(--cg-ink)" : "var(--cg-surface)",
                color: activeTab === tab.id ? "var(--cg-surface)" : "var(--cg-ink)",
                cursor: "pointer",
                fontWeight: 500,
                fontSize: "0.87rem",
              }}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {activeTab === "explorer" && (
          <Explorer
            focusArxivId={focusArxivId}
            onClearFocus={() => setFocusArxivId(null)}
          />
        )}
        {activeTab === "gaps" && <GapFinder onOpenPaperInExplorer={openPaperInExplorer} />}
        {activeTab === "reviewer" && <Reviewer onOpenPaperInExplorer={openPaperInExplorer} />}
        {activeTab === "ingest" && <Ingest onOpenInExplorer={openPaperInExplorer} />}
      </main>
    </div>
  );
}
