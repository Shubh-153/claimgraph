import { useMemo, useRef, useState } from "react";
import type { GraphEdge, GraphNode } from "../api/client";
import { edgeToneColor } from "./CitationText";

type VisualNodeKind = "Claim" | "Paper" | "Method" | "Dataset";

interface VisualNode {
  id: string;
  kind: VisualNodeKind;
  label: string;
  sublabel?: string;
  x: number;
  y: number;
  radius: number;
  arxivId?: string;
  claimNode?: GraphNode;
  primaryClaimId?: string;
}

interface VisualEdge {
  id: string;
  source: string;
  target: string;
  kind: "claim" | "structural";
  label: string;
  color: string;
  rawEdge?: GraphEdge;
}

interface GraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedClaimId: string | null;
  highlightedArxivId: string | null;
  loading?: boolean;
  onSelectClaim: (claimId: string, edge?: GraphEdge) => void;
}

const SVG_WIDTH = 920;
const SVG_HEIGHT = 540;

function truncateLabel(value: string, maxLen: number): string {
  const clean = value.replace(/\s+/g, " ").trim();
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen - 1)}…`;
}

export function GraphCanvas({
  nodes,
  edges,
  selectedClaimId,
  highlightedArxivId,
  loading = false,
  onSelectClaim,
}: GraphCanvasProps) {
  const [showPapers, setShowPapers] = useState(true);
  const [showMethods, setShowMethods] = useState(true);
  const [showDatasets, setShowDatasets] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
  });

  const { visualNodes, visualEdges, nodeById, counts } = useMemo(() => {
    const vNodes: VisualNode[] = [];
    const vEdges: VisualEdge[] = [];
    const map = new Map<string, VisualNode>();

    const claimCount = nodes.length;
    const cx = SVG_WIDTH / 2;
    const cy = SVG_HEIGHT / 2;

    // Place Claim nodes in an inner-to-mid deterministic multi-ring layout grouped by arxiv_id.
    const sortedClaims = [...nodes].sort((a, b) =>
      String(a.arxiv_id ?? "").localeCompare(String(b.arxiv_id ?? "")),
    );
    sortedClaims.forEach((node, idx) => {
      const id = String(node.claim_id || node.id);
      const ring = idx % 2 === 0 ? 1 : 0.72;
      const angle = (2 * Math.PI * idx) / Math.max(claimCount, 1) - Math.PI / 2;
      const rx = Math.min(220, 95 + claimCount * 4.5) * ring;
      const ry = Math.min(155, 70 + claimCount * 3.2) * ring;
      const vn: VisualNode = {
        id,
        kind: "Claim",
        label: truncateLabel(node.statement || id, 30),
        sublabel: node.arxiv_id ? `${node.arxiv_id} · ${node.section_ref || "Sec?"}` : node.section_ref,
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
        radius: 13,
        arxivId: node.arxiv_id,
        claimNode: node,
        primaryClaimId: id,
      };
      vNodes.push(vn);
      map.set(id, vn);
    });

    // Helper to add satellite hubs (Papers top-left/bottom-left, Methods right/outer, Datasets outer-bottom)
    const paperMap = new Map<string, string[]>();
    const methodMap = new Map<string, string[]>();
    const datasetMap = new Map<string, string[]>();

    for (const node of sortedClaims) {
      const cid = String(node.claim_id || node.id);
      if (node.arxiv_id) {
        const list = paperMap.get(node.arxiv_id) ?? [];
        list.push(cid);
        paperMap.set(node.arxiv_id, list);
      }
      for (const m of node.methods ?? []) {
        if (!m) continue;
        const list = methodMap.get(m) ?? [];
        list.push(cid);
        methodMap.set(m, list);
      }
      for (const d of node.datasets ?? []) {
        if (!d) continue;
        const list = datasetMap.get(d) ?? [];
        list.push(cid);
        datasetMap.set(d, list);
      }
    }

    const placeSatellites = (
      entries: Array<[string, string[]]>,
      prefix: string,
      kind: VisualNodeKind,
      angleStart: number,
      angleSpan: number,
      rx: number,
      ry: number,
      radius: number,
    ) => {
      const total = entries.length;
      entries.forEach(([name, claimIds], idx) => {
        const vid = `${prefix}:${name}`;
        const frac = total === 1 ? 0.5 : idx / Math.max(total - 1, 1);
        const angle = angleStart + frac * angleSpan;
        const vn: VisualNode = {
          id: vid,
          kind,
          label: truncateLabel(name, 22),
          sublabel: `${claimIds.length} claim${claimIds.length === 1 ? "" : "s"}`,
          x: cx + rx * Math.cos(angle),
          y: cy + ry * Math.sin(angle),
          radius,
          arxivId: kind === "Paper" ? name : undefined,
          primaryClaimId: claimIds[0],
        };
        vNodes.push(vn);
        map.set(vid, vn);
        for (const cid of claimIds) {
          vEdges.push({
            id: `${vid}->${cid}`,
            source: vid,
            target: cid,
            kind: "structural",
            label: kind === "Paper" ? "PROPOSES" : kind === "Method" ? "USES_METHOD" : "EVALUATED_ON",
            color: "#d6d1c4",
          });
        }
      });
    };

    if (showPapers) {
      const paperEntries = Array.from(paperMap.entries()).slice(0, 12);
      placeSatellites(paperEntries, "paper", "Paper", -Math.PI * 0.9, Math.PI * 0.64, 375, 220, 16);
    }
    if (showMethods) {
      const methodEntries = Array.from(methodMap.entries())
        .sort((a, b) => b[1].length - a[1].length)
        .slice(0, 10);
      placeSatellites(methodEntries, "method", "Method", -Math.PI * 0.14, Math.PI * 0.56, 385, 220, 14);
    }
    if (showDatasets) {
      const datasetEntries = Array.from(datasetMap.entries())
        .sort((a, b) => b[1].length - a[1].length)
        .slice(0, 10);
      placeSatellites(datasetEntries, "dataset", "Dataset", Math.PI * 0.56, Math.PI * 0.4, 360, 220, 14);
    }

    // Real claim-to-claim edges
    edges.forEach((edge, idx) => {
      if (!map.has(edge.source) || !map.has(edge.target)) return;
      const edgeLabel = String(edge.label || edge.data?.label || edge.type || "CONTRADICTS");
      vEdges.push({
        id: `claim-edge-${edge.source}-${edge.target}-${idx}`,
        source: edge.source,
        target: edge.target,
        kind: "claim",
        label: edgeLabel,
        color: edgeToneColor(edgeLabel),
        rawEdge: edge,
      });
    });

    return {
      visualNodes: vNodes,
      visualEdges: vEdges,
      nodeById: map,
      counts: {
        claims: sortedClaims.length,
        papers: showPapers ? Math.min(paperMap.size, 12) : 0,
        methods: showMethods ? Math.min(methodMap.size, 10) : 0,
        datasets: showDatasets ? Math.min(datasetMap.size, 10) : 0,
      },
    };
  }, [nodes, edges, showPapers, showMethods, showDatasets]);

  const nodeFill = (kind: VisualNodeKind, isHighlighted: boolean): string => {
    if (isHighlighted) return "var(--cg-accent)";
    switch (kind) {
      case "Paper":
        return "var(--cg-ink)";
      case "Method":
        return "var(--cg-accent)";
      case "Dataset":
        return "var(--cg-nuance)";
      default:
        return "var(--cg-surface)";
    }
  };

  const nodeStroke = (kind: VisualNodeKind, isSelected: boolean, isHighlighted: boolean): string => {
    if (isSelected || isHighlighted) return "var(--cg-accent)";
    switch (kind) {
      case "Paper":
        return "var(--cg-ink)";
      case "Method":
        return "var(--cg-accent)";
      case "Dataset":
        return "var(--cg-nuance)";
      default:
        return "var(--cg-ink)";
    }
  };

  const hoveredNode = hoveredId ? nodeById.get(hoveredId) : undefined;

  return (
    <section
      style={{
        background: "var(--cg-surface)",
        border: "1px solid var(--cg-border)",
        borderRadius: "var(--cg-radius)",
        padding: "1rem 1.25rem",
        display: "flex",
        flexDirection: "column",
        gap: "0.75rem",
      }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
        }}
      >
        <div>
          <strong style={{ fontSize: "1rem" }}>Claim Knowledge Graph</strong>
          <span
            style={{
              marginLeft: "0.65rem",
              color: "var(--cg-ink-muted)",
              fontSize: "0.8rem",
              fontFamily: "var(--cg-font-mono)",
            }}
          >
            {counts.claims} claims · {edges.length} claim edges · {counts.papers} papers ·{" "}
            {counts.methods} methods · {counts.datasets} datasets
          </span>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.4rem" }}>
          {[
            { label: "Papers", active: showPapers, toggle: () => setShowPapers((v) => !v) },
            { label: "Methods", active: showMethods, toggle: () => setShowMethods((v) => !v) },
            { label: "Datasets", active: showDatasets, toggle: () => setShowDatasets((v) => !v) },
          ].map((item) => (
            <button
              key={item.label}
              type="button"
              onClick={item.toggle}
              style={{
                padding: "0.25rem 0.6rem",
                fontSize: "0.75rem",
                borderRadius: "999px",
                border: "1px solid var(--cg-border)",
                background: item.active ? "var(--cg-surface-muted)" : "var(--cg-surface)",
                color: item.active ? "var(--cg-ink)" : "var(--cg-ink-muted)",
                fontWeight: item.active ? 600 : 400,
                cursor: "pointer",
              }}
            >
              {item.active ? "✓ " : "+ "}
              {item.label}
            </button>
          ))}
          <span style={{ width: "1px", height: "18px", background: "var(--cg-border)" }} />
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.2, Number((z + 0.15).toFixed(2))))}
            title="Zoom in"
            style={zoomBtnStyle}
          >
            +
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.55, Number((z - 0.15).toFixed(2))))}
            title="Zoom out"
            style={zoomBtnStyle}
          >
            −
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            title="Reset viewport"
            style={zoomBtnStyle}
          >
            Reset
          </button>
        </div>
      </div>

      {/* Color-coded legend */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "1rem",
          fontSize: "0.76rem",
          color: "var(--cg-ink-muted)",
          paddingBottom: "0.25rem",
          borderBottom: "1px solid var(--cg-border)",
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
          <span style={{ width: 10, height: 10, borderRadius: "50%", border: "2px solid var(--cg-ink)", background: "var(--cg-surface)" }} />
          Claim
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
          <span style={{ width: 10, height: 10, borderRadius: 2, background: "var(--cg-ink)" }} />
          Paper
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
          <span style={{ width: 10, height: 10, borderRadius: "50%", background: "var(--cg-accent)" }} />
          Method
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
          <span style={{ width: 10, height: 10, borderRadius: "50%", background: "var(--cg-nuance)" }} />
          Dataset
        </span>
        <span style={{ color: "var(--cg-supports)", fontWeight: 600 }}>━━ SUPPORTS</span>
        <span style={{ color: "var(--cg-contradicts)", fontWeight: 600 }}>━━ CONTRADICTS</span>
        <span style={{ color: "var(--cg-nuance)", fontWeight: 600 }}>━━ CONDITIONAL_NUANCE</span>
      </div>

      {loading ? (
        <div style={{ padding: "4rem 1rem", textAlign: "center", color: "var(--cg-ink-muted)" }}>
          Querying Neo4j claim subgraph…
        </div>
      ) : nodes.length === 0 ? (
        <div style={{ padding: "4rem 1rem", textAlign: "center", color: "var(--cg-ink-muted)" }}>
          No claims matched the current filters. Adjust filters or ingest papers to populate the graph.
        </div>
      ) : (
        <div
          style={{
            position: "relative",
            background: "var(--cg-bg)",
            border: "1px solid var(--cg-border)",
            borderRadius: "var(--cg-radius)",
            overflow: "hidden",
            userSelect: "none",
          }}
        >
          <svg
            viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
            style={{
              width: "100%",
              height: "460px",
              display: "block",
              cursor: dragRef.current.active ? "grabbing" : "grab",
            }}
            onMouseDown={(e) => {
              if ((e.target as HTMLElement).closest("[data-graph-interactive='true']")) return;
              dragRef.current = {
                active: true,
                startX: e.clientX,
                startY: e.clientY,
                origX: pan.x,
                origY: pan.y,
              };
            }}
            onMouseMove={(e) => {
              if (!dragRef.current.active) return;
              setPan({
                x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
                y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
              });
            }}
            onMouseUp={() => {
              dragRef.current.active = false;
            }}
            onMouseLeave={() => {
              dragRef.current.active = false;
            }}
          >
            <g
              transform={`translate(${SVG_WIDTH / 2 + pan.x}, ${SVG_HEIGHT / 2 + pan.y}) scale(${zoom}) translate(${-SVG_WIDTH / 2}, ${-SVG_HEIGHT / 2})`}
            >
              {/* Structural links first */}
              {visualEdges
                .filter((e) => e.kind === "structural")
                .map((edge) => {
                  const s = nodeById.get(edge.source);
                  const t = nodeById.get(edge.target);
                  if (!s || !t) return null;
                  const dimmed =
                    highlightedArxivId &&
                    s.arxivId !== highlightedArxivId &&
                    t.arxivId !== highlightedArxivId;
                  return (
                    <line
                      key={edge.id}
                      x1={s.x}
                      y1={s.y}
                      x2={t.x}
                      y2={t.y}
                      stroke={edge.color}
                      strokeWidth={1}
                      strokeDasharray="3 3"
                      opacity={dimmed ? 0.25 : 0.75}
                    />
                  );
                })}

              {/* Claim-to-Claim semantic edges */}
              {visualEdges
                .filter((e) => e.kind === "claim")
                .map((edge) => {
                  const s = nodeById.get(edge.source);
                  const t = nodeById.get(edge.target);
                  if (!s || !t) return null;
                  const mx = (s.x + t.x) / 2;
                  const my = (s.y + t.y) / 2;
                  const isEdgeSelected =
                    selectedClaimId === edge.source || selectedClaimId === edge.target;
                  return (
                    <g
                      key={edge.id}
                      data-graph-interactive="true"
                      style={{ cursor: "pointer" }}
                      onClick={() => onSelectClaim(edge.source, edge.rawEdge)}
                    >
                      <line
                        x1={s.x}
                        y1={s.y}
                        x2={t.x}
                        y2={t.y}
                        stroke="transparent"
                        strokeWidth={14}
                      />
                      <line
                        x1={s.x}
                        y1={s.y}
                        x2={t.x}
                        y2={t.y}
                        stroke={edge.color}
                        strokeWidth={isEdgeSelected ? 2.8 : 2}
                        opacity={0.92}
                      />
                      <rect
                        x={mx - 42}
                        y={my - 9}
                        width={84}
                        height={16}
                        rx={4}
                        fill="var(--cg-surface)"
                        stroke={edge.color}
                        strokeWidth={1}
                      />
                      <text
                        x={mx}
                        y={my + 3}
                        textAnchor="middle"
                        fontSize={8.5}
                        fontWeight={600}
                        fontFamily="var(--cg-font-mono)"
                        fill={edge.color}
                      >
                        {edge.label === "CONDITIONAL_NUANCE" ? "NUANCE" : edge.label}
                      </text>
                    </g>
                  );
                })}

              {/* Nodes */}
              {visualNodes.map((vn) => {
                const isSelected = vn.kind === "Claim" && vn.id === selectedClaimId;
                const isArxivMatch = Boolean(highlightedArxivId && vn.arxivId === highlightedArxivId);
                const dimmed = Boolean(
                  highlightedArxivId && !isArxivMatch && vn.kind === "Claim",
                );
                const isHovered = hoveredId === vn.id;
                const fill = nodeFill(vn.kind, isArxivMatch);
                const stroke = nodeStroke(vn.kind, isSelected, isArxivMatch);

                return (
                  <g
                    key={vn.id}
                    data-graph-interactive="true"
                    transform={`translate(${vn.x}, ${vn.y})`}
                    style={{ cursor: "pointer" }}
                    opacity={dimmed ? 0.35 : 1}
                    onMouseEnter={() => setHoveredId(vn.id)}
                    onMouseLeave={() => setHoveredId((prev) => (prev === vn.id ? null : prev))}
                    onClick={() => {
                      if (vn.primaryClaimId) {
                        onSelectClaim(vn.primaryClaimId);
                      }
                    }}
                  >
                    {(isSelected || isArxivMatch) && (
                      <circle
                        r={vn.radius + 6}
                        fill="none"
                        stroke="var(--cg-accent)"
                        strokeWidth={2}
                        strokeDasharray="3 2"
                      />
                    )}
                    {vn.kind === "Paper" ? (
                      <rect
                        x={-vn.radius}
                        y={-vn.radius * 0.78}
                        width={vn.radius * 2}
                        height={vn.radius * 1.56}
                        rx={4}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={isHovered || isSelected ? 2.5 : 1.5}
                      />
                    ) : (
                      <circle
                        r={vn.radius}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={isHovered || isSelected ? 2.6 : 1.75}
                      />
                    )}
                    <text
                      y={3}
                      textAnchor="middle"
                      fontSize={9}
                      fontWeight={700}
                      fontFamily="var(--cg-font-mono)"
                      fill={vn.kind === "Claim" && !isArxivMatch ? "var(--cg-ink)" : "#ffffff"}
                    >
                      {vn.kind[0]}
                    </text>
                    {(vn.kind !== "Claim" ||
                      counts.claims <= 24 ||
                      isHovered ||
                      isSelected ||
                      isArxivMatch ||
                      zoom >= 1.3) && (
                      <text
                        y={vn.radius + 12}
                        textAnchor="middle"
                        fontSize={vn.kind === "Claim" ? 9.5 : 10}
                        fontWeight={vn.kind === "Claim" ? 500 : 600}
                        fill="var(--cg-ink)"
                      >
                        {vn.label}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          </svg>

          {hoveredNode && (
            <div
              style={{
                position: "absolute",
                left: "0.75rem",
                bottom: "0.75rem",
                maxWidth: "460px",
                background: "var(--cg-surface)",
                border: "1px solid var(--cg-border)",
                borderRadius: "var(--cg-radius)",
                padding: "0.55rem 0.75rem",
                fontSize: "0.8rem",
                boxShadow: "0 4px 12px rgba(27,27,24,0.08)",
                pointerEvents: "none",
              }}
            >
              <div style={{ fontWeight: 600, fontFamily: "var(--cg-font-mono)", fontSize: "0.72rem", color: "var(--cg-ink-muted)" }}>
                {hoveredNode.kind.toUpperCase()} {hoveredNode.sublabel ? `· ${hoveredNode.sublabel}` : ""}
              </div>
              <div style={{ marginTop: "0.2rem" }}>
                {hoveredNode.claimNode?.statement || hoveredNode.label}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

const zoomBtnStyle: React.CSSProperties = {
  padding: "0.22rem 0.55rem",
  borderRadius: "var(--cg-radius)",
  border: "1px solid var(--cg-border)",
  background: "var(--cg-surface)",
  color: "var(--cg-ink)",
  fontSize: "0.78rem",
  fontFamily: "var(--cg-font-mono)",
  cursor: "pointer",
};
