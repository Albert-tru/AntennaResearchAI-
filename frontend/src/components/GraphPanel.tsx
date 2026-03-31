"use client";

import { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";

import {
  fetchGraph,
  fetchGraphNodeDetail,
  type GraphEvidenceChunk,
  type GraphNode,
  type GraphNodeDetail,
  type GraphResponse,
} from "../lib/api";

const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), {
  ssr: false,
});

type ViewNode = GraphNode & {
  color: string;
  val: number;
  labelSize: number;
  selected?: boolean;
};

type ViewLink = {
  source: string;
  target: string;
  color: string;
  width: number;
};

function nodeColor(type: string): string {
  if (type === "Paper") return "#0f4c81";
  if (type === "Chunk") return "#1f9d7a";
  if (type === "FrequencyBand") return "#ff8f3f";
  if (type === "AntennaType") return "#d63384";
  if (type === "Technique") return "#6e5af0";
  if (type === "PerformanceMetric") return "#b87900";
  return "#6b7280";
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildEvidenceKeywords(detail: GraphNodeDetail | null): string[] {
  if (!detail?.node) return [];
  const raw = [
    String(detail.node.label || ""),
    String(detail.node.name || ""),
    String(detail.node.id || ""),
  ];

  const expanded = raw
    .flatMap((item) => item.split(/[\s_:\-/]+/g))
    .map((item) => item.trim())
    .filter((item) => item.length >= 2 && !/^\d+$/.test(item));

  return Array.from(new Set(expanded)).slice(0, 8);
}

function normalizeEvidenceText(text: string): string {
  const canonical = String(text || "").replace(/\r\n?/g, "\n");
  if (!canonical.trim()) return "";

  const paragraphs = canonical
    .split(/\n\s*\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((paragraph) => {
      const merged = paragraph
        .split(/\n+/)
        .map((line) => line.trim())
        .filter(Boolean)
        .join(" ");

      return merged
        .replace(/([\u4e00-\u9fff])\s+([\u4e00-\u9fff])/g, "$1$2")
        .replace(/([\u4e00-\u9fff])\s+([，。！？；：、])/g, "$1$2")
        .replace(/([（【《“‘])\s+/g, "$1")
        .replace(/\s+([）】》”’])/g, "$1")
        .replace(/\s{2,}/g, " ")
        .trim();
    });

  return paragraphs.join("\n\n");
}

function renderHighlightedText(text: string, keywords: string[]): React.ReactNode {
  if (!text) return "";
  if (!keywords.length) return text;

  const valid = Array.from(new Set(keywords.map((k) => k.trim()).filter((k) => k.length >= 2))).sort(
    (a, b) => b.length - a.length,
  );
  if (!valid.length) return text;

  const pattern = valid.map((k) => escapeRegExp(k)).join("|");
  if (!pattern) return text;

  const regex = new RegExp(`(${pattern})`, "gi");
  const parts = text.split(regex);

  return parts.map((part, idx) => {
    if (!part) return null;
    const isKeyword = valid.some((k) => part.toLowerCase() === k.toLowerCase());
    if (!isKeyword) return <span key={`txt-${idx}`}>{part}</span>;
    return (
      <mark key={`kw-${idx}`} className="rounded bg-[#ffe082] px-[2px] text-[#2e2e2e]">
        {part}
      </mark>
    );
  });
}

function formatPageLabel(ev: GraphEvidenceChunk): string {
  const start = Number(ev.page_start || 0);
  const end = Number(ev.page_end || 0);
  if (start <= 0 && end <= 0) return "页码: -";
  if (end > start) return `页码: p${start}-p${end}`;
  return `页码: p${start || end}`;
}

export default function GraphPanel({
  query,
  focusType,
  interactive = true,
}: {
  query: string;
  focusType: string;
  interactive?: boolean;
}) {
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [error, setError] = useState("");
  const [showChunks, setShowChunks] = useState(false);
  const [showFrequencies, setShowFrequencies] = useState(true);

  const [selectedNodeId, setSelectedNodeId] = useState("");
  const [nodeDetail, setNodeDetail] = useState<GraphNodeDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const [expandedEvidenceIds, setExpandedEvidenceIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    const q = query.trim();

    let alive = true;
    const timer = setTimeout(() => {
      fetchGraph(q, focusType)
        .then((res) => {
          if (!alive) return;
          setGraph(res);
          setError("");
        })
        .catch((e) => {
          if (!alive) return;
          setGraph(null);
          setError(e instanceof Error ? e.message : "graph load failed");
        });
    }, 240);

    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [query, focusType]);

  const viewGraph = useMemo(() => {
    const rawNodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
    const rawLinks = Array.isArray(graph?.links) ? graph.links : [];

    const highlightedIds = new Set(rawNodes.filter((n) => Boolean(n.highlighted)).map((n) => String(n.id)));

    const visibleNodes = rawNodes.filter((n) => {
      const t = String(n.type || "Entity");
      if (!showChunks && t === "Chunk" && !n.highlighted && String(n.id) !== selectedNodeId) return false;
      if (!showFrequencies && t === "FrequencyBand" && !n.highlighted && String(n.id) !== selectedNodeId) return false;
      return true;
    });

    const visibleIds = new Set(visibleNodes.map((n) => String(n.id)));

    const nodes: ViewNode[] = visibleNodes.map((n) => {
      const t = String(n.type || "Entity");
      const highlighted = Boolean(n.highlighted);
      const selected = String(n.id) === selectedNodeId;
      return {
        ...n,
        type: t,
        selected,
        color: nodeColor(t),
        labelSize: selected ? 12.8 : highlighted ? 11.8 : 10.6,
        val: selected ? 10.8 : highlighted ? 8.8 : t === "Paper" ? 7.3 : t === "Chunk" ? 5.7 : 6.0,
      };
    });

    const links: ViewLink[] = rawLinks
      .filter((l) => visibleIds.has(String(l.source)) && visibleIds.has(String(l.target)))
      .map((l) => {
        const source = String(l.source);
        const target = String(l.target);
        const connectedToHighlight = highlightedIds.has(source) || highlightedIds.has(target);
        const connectedToSelected = source === selectedNodeId || target === selectedNodeId;
        return {
          source,
          target,
          color: connectedToSelected
            ? "rgba(13,110,253,0.78)"
            : connectedToHighlight
              ? "rgba(70,70,70,0.42)"
              : "rgba(134,142,150,0.23)",
          width: connectedToSelected ? 3.2 : connectedToHighlight ? 2.1 : String(l.type || "") === "MENTIONS" ? 1.0 : 1.25,
        };
      });

    return { nodes, links };
  }, [graph, showChunks, showFrequencies, selectedNodeId]);

  const chunkTotal = useMemo(() => {
    const rawNodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
    return rawNodes.filter((n) => String(n.type || "Entity") === "Chunk").length;
  }, [graph]);

  const freqTotal = useMemo(() => {
    const rawNodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
    return rawNodes.filter((n) => String(n.type || "Entity") === "FrequencyBand").length;
  }, [graph]);

  const evidenceKeywords = useMemo(() => buildEvidenceKeywords(nodeDetail), [nodeDetail]);

  const antennas = graph?.query_entities?.antennas || [];
  const freqs = graph?.query_entities?.frequencies || [];
  const scenarios = graph?.query_entities?.scenarios || [];
  const directivities = graph?.query_entities?.directivities || [];
  const techniques = graph?.query_entities?.techniques || [];
  const metrics = graph?.query_entities?.metrics || [];

  const closeDrawer = () => {
    setSelectedNodeId("");
    setNodeDetail(null);
    setDetailError("");
    setExpandedEvidenceIds({});
  };

  const onNodeClick = async (node: GraphNode) => {
    const id = String(node.id || "");
    if (!id) return;

    if (id === selectedNodeId) {
      closeDrawer();
      return;
    }

    setSelectedNodeId(id);
    setDetailLoading(true);
    setDetailError("");
    setExpandedEvidenceIds({});
    try {
      const detail = await fetchGraphNodeDetail(id, 8);
      setNodeDetail(detail);
    } catch (e) {
      setNodeDetail(null);
      setDetailError(e instanceof Error ? e.message : "load node detail failed");
    } finally {
      setDetailLoading(false);
    }
  };

  const drawerOpen = Boolean(selectedNodeId || detailLoading || detailError || nodeDetail);

  const toggleEvidenceExpand = (evidenceId: string) => {
    setExpandedEvidenceIds((prev) => ({
      ...prev,
      [evidenceId]: !prev[evidenceId],
    }));
  };

  return (
    <div className="relative overflow-hidden rounded-2xl border border-ink/20 bg-gradient-to-b from-white/92 via-[#f8fbff]/90 to-[#eef5f2]/92 p-3 shadow-[0_8px_30px_rgba(12,26,42,0.08)] backdrop-blur-[1px]">
      <div className="mb-2 flex flex-wrap items-center gap-3 px-1 text-xs opacity-85">
        <span>route: {graph?.route || "-"}</span>
        <span>hits: {typeof graph?.hits === "number" ? graph.hits : "-"}</span>
        <span>highlighted: {typeof graph?.highlighted_count === "number" ? graph.highlighted_count : "-"}</span>
        <span>elapsed: {typeof graph?.elapsed_ms === "number" ? `${Math.round(graph.elapsed_ms)} ms` : "-"}</span>
      </div>

      <div className="mb-3 flex flex-wrap gap-2 px-1 text-xs">
        <span className="rounded bg-[#1d4f8f]/15 px-2 py-1">Paper</span>
        <span className="rounded bg-[#26a269]/15 px-2 py-1">Chunk</span>
        <span className="rounded bg-[#ff8c42]/15 px-2 py-1">FrequencyBand</span>
        <span className="rounded bg-[#d6336c]/15 px-2 py-1">AntennaType</span>
        <span className="rounded bg-[#8c5cff]/15 px-2 py-1">Technique</span>
        <span className="rounded bg-[#c77d00]/15 px-2 py-1">PerformanceMetric</span>
        <span className="rounded border border-amber-300/60 bg-amber-100/70 px-2 py-1 text-amber-900">Highlighted</span>
        <button
          type="button"
          onClick={() => setShowChunks((v) => !v)}
          className="rounded border border-ink/25 bg-white/85 px-2 py-1 text-xs"
        >
          {showChunks ? "隐藏 Chunk" : `显示 Chunk (${chunkTotal})`}
        </button>
        <button
          type="button"
          onClick={() => setShowFrequencies((v) => !v)}
          className="rounded border border-ink/25 bg-white/85 px-2 py-1 text-xs"
        >
          {showFrequencies ? "隐藏频段" : `显示频段 (${freqTotal})`}
        </button>
      </div>

      <div className="mb-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-6">
        <div className="rounded-md bg-white/80 p-2">
          <p className="font-semibold">query frequencies</p>
          <p className="mt-1 break-words opacity-80">{freqs.length ? freqs.join(", ") : "-"}</p>
        </div>
        <div className="rounded-md bg-white/80 p-2">
          <p className="font-semibold">query antennas</p>
          <p className="mt-1 break-words opacity-80">{antennas.length ? antennas.join(", ") : "-"}</p>
        </div>
        <div className="rounded-md bg-white/80 p-2">
          <p className="font-semibold">query scenarios</p>
          <p className="mt-1 break-words opacity-80">{scenarios.length ? scenarios.join(", ") : "-"}</p>
        </div>
        <div className="rounded-md bg-white/80 p-2">
          <p className="font-semibold">query directivities</p>
          <p className="mt-1 break-words opacity-80">{directivities.length ? directivities.join(", ") : "-"}</p>
        </div>
        <div className="rounded-md bg-white/80 p-2">
          <p className="font-semibold">query techniques</p>
          <p className="mt-1 break-words opacity-80">{techniques.length ? techniques.join(", ") : "-"}</p>
        </div>
        <div className="rounded-md bg-white/80 p-2">
          <p className="font-semibold">query metrics</p>
          <p className="mt-1 break-words opacity-80">{metrics.length ? metrics.join(", ") : "-"}</p>
        </div>
      </div>

      {error ? <p className="mb-2 rounded border border-red-200 bg-red-50 p-2 text-xs text-red-700">图谱加载失败: {error}</p> : null}

      <div className={`h-[520px] rounded-lg border border-white/70 bg-[radial-gradient(circle_at_15%_18%,rgba(255,255,255,0.96),rgba(245,249,255,0.88)_36%,rgba(235,244,239,0.84)_72%)] ${interactive ? "cursor-grab active:cursor-grabbing" : "opacity-95"}`}>
        <ForceGraph2D
          graphData={viewGraph}
          nodeRelSize={3.8}
          linkColor={(l: any) => l.color || "rgba(130,130,130,0.22)"}
          linkWidth={(l: any) => l.width || 1}
          nodeColor={(n: any) => n.color}
          nodeVal={(n: any) => n.val}
          nodeLabel={(n: any) => `${String(n.type || "Node")}: ${String(n.label || n.id)}`}
          enablePointerInteraction={interactive}
          enablePanInteraction={interactive}
          enableZoomInteraction={interactive}
          enableNodeDrag={interactive}
          onNodeClick={(n: any) => onNodeClick(n as GraphNode)}
          nodeCanvasObjectMode={() => "after"}
          nodeCanvasObject={(node: any, ctx: CanvasRenderingContext2D, globalScale: number) => {
            const isHighlighted = Boolean(node.highlighted);
            const isSelected = Boolean(node.selected);

            if (isHighlighted) {
              ctx.beginPath();
              ctx.arc(node.x, node.y, 9.4, 0, 2 * Math.PI, false);
              ctx.fillStyle = "rgba(255, 205, 96, 0.22)";
              ctx.fill();
              ctx.beginPath();
              ctx.arc(node.x, node.y, 6.9, 0, 2 * Math.PI, false);
              ctx.strokeStyle = "rgba(255, 171, 0, 0.95)";
              ctx.lineWidth = 1.8;
              ctx.stroke();
            }

            if (isSelected) {
              ctx.beginPath();
              ctx.arc(node.x, node.y, 12.0, 0, 2 * Math.PI, false);
              ctx.fillStyle = "rgba(33, 113, 237, 0.16)";
              ctx.fill();
              ctx.beginPath();
              ctx.arc(node.x, node.y, 9.3, 0, 2 * Math.PI, false);
              ctx.strokeStyle = "rgba(11, 105, 199, 0.96)";
              ctx.lineWidth = 2.25;
              ctx.stroke();
            }

            if (globalScale < 1.0) return;
            const label = String(node.label || node.id || "");
            const max = isSelected ? 30 : isHighlighted ? 26 : 20;
            const text = label.length > max ? `${label.slice(0, max)}...` : label;
            const baseLabelSize = typeof node.labelSize === "number" ? node.labelSize : isSelected ? 12.8 : 10.8;
            const fontSize = baseLabelSize / globalScale;
            ctx.font = `600 ${fontSize}px "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif`;

            const metrics = ctx.measureText(text);
            const padX = 4 / globalScale;
            const padY = 2.4 / globalScale;
            const boxX = node.x + 3.5;
            const boxY = node.y - fontSize + 2;
            const boxW = metrics.width + padX * 2;
            const boxH = fontSize + padY * 2;

            ctx.fillStyle = isSelected ? "rgba(255,255,255,0.94)" : "rgba(255,255,255,0.82)";
            ctx.fillRect(boxX, boxY, boxW, boxH);

            ctx.fillStyle = isSelected ? "rgba(7,20,36,0.98)" : "rgba(25,32,43,0.9)";
            ctx.fillText(text, boxX + padX, node.y + 2.4);
          }}
        />
      </div>

      {drawerOpen ? (
        <>
          <button
            type="button"
            aria-label="close node drawer backdrop"
            onClick={closeDrawer}
            className="absolute inset-0 z-40 bg-black/18"
          />
          <aside className="absolute right-3 top-3 z-50 h-[calc(100%-1.5rem)] w-[420px] max-w-[calc(100%-1.5rem)] overflow-y-auto rounded-lg border border-ink/20 bg-white p-3 shadow-2xl">
            <div className="mb-2 flex items-center justify-between">
              <p className="text-sm font-semibold">节点详情</p>
              <button
                type="button"
                onClick={closeDrawer}
                className="rounded border border-ink/20 px-2 py-1 text-xs"
              >
                关闭
              </button>
            </div>

            {detailLoading ? <p className="text-xs opacity-70">加载节点详情中...</p> : null}
            {detailError ? <p className="rounded border border-red-200 bg-red-50 p-2 text-xs text-red-700">详情加载失败: {detailError}</p> : null}

            {nodeDetail ? (
              <div className="space-y-3">
                <div className="rounded border border-ink/10 bg-white p-2">
                  <p className="text-xs opacity-70">{String(nodeDetail.node.type || "Entity")}</p>
                  <p className="text-sm font-semibold break-words">{String(nodeDetail.node.label || nodeDetail.node.id)}</p>
                  <p className="mt-1 text-xs break-all opacity-70">id: {String(nodeDetail.node.id)}</p>
                  <p className="mt-1 text-xs text-[#0b69c7]">当前选中节点</p>
                  <p className="mt-1 text-xs opacity-80">neighbors: {nodeDetail.neighbor_count}</p>
                </div>

                <div>
                  <p className="mb-1 text-xs font-semibold">证据段落</p>
                  {evidenceKeywords.length > 0 ? (
                    <div className="mb-2 flex flex-wrap gap-1">
                      {evidenceKeywords.map((kw) => (
                        <span key={kw} className="rounded bg-[#e8f2ff] px-2 py-[2px] text-[11px] text-[#0b69c7]">
                          {kw}
                        </span>
                      ))}
                    </div>
                  ) : null}

                  {nodeDetail.evidence_chunks.length === 0 ? (
                    <p className="rounded border border-amber-200 bg-amber-50 p-2 text-xs text-amber-700">暂无证据段落。</p>
                  ) : (
                    <div className="space-y-2">
                      {nodeDetail.evidence_chunks.map((ev) => (
                        <div key={`${ev.chunk_id}-${ev.edge_type}`} className="rounded border border-ink/10 bg-white p-2 text-xs">
                          <p className="font-semibold break-words">{ev.source}</p>
                          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-600">
                            <span>{formatPageLabel(ev)}</span>
                            <span>章节: {ev.section_title || "Unknown"}</span>
                            <span>段落: para {ev.paragraph_index ?? 0}</span>
                          </div>
                          <p className="mt-1 text-[11px] text-slate-600">conf: {Number(ev.confidence || 0).toFixed(2)} · {ev.edge_type}</p>

                          {(ev.contains_formula || ev.contains_image) ? (
                            <div className="mt-2 flex flex-wrap gap-1">
                              {ev.contains_formula ? <span className="rounded bg-[#fff4e5] px-2 py-[2px] text-[11px] text-[#8a5a00]">包含公式</span> : null}
                              {ev.contains_image ? <span className="rounded bg-[#eef6ff] px-2 py-[2px] text-[11px] text-[#1d4f8f]">包含图片</span> : null}
                              {(ev.formula_placeholders || []).slice(0, 2).map((token) => (
                                <span key={`fml-${ev.chunk_id}-${token}`} className="rounded border border-[#f0d9b5] bg-[#fff9ef] px-2 py-[2px] text-[10px] text-[#8a5a00]">
                                  {token}
                                </span>
                              ))}
                              {(ev.image_placeholders || []).slice(0, 2).map((token) => (
                                <span key={`img-${ev.chunk_id}-${token}`} className="rounded border border-[#cddff8] bg-[#f5f9ff] px-2 py-[2px] text-[10px] text-[#1d4f8f]">
                                  {token}
                                </span>
                              ))}
                            </div>
                          ) : null}

                          {(() => {
                            const evidenceId = `${ev.chunk_id}-${ev.edge_type}`;
                            const rawText = String(ev.text || "");
                            const normalizedText = normalizeEvidenceText(rawText);
                            const isExpanded = Boolean(expandedEvidenceIds[evidenceId]);
                            const needsPreview = normalizedText.length > 320;
                            const previewText = needsPreview ? `${normalizedText.slice(0, 320)}...` : normalizedText;
                            const shownText = isExpanded ? normalizedText : previewText;

                            return (
                              <>
                                <div
                                  className="mt-2 whitespace-pre-line break-words leading-7 text-[13px] text-slate-800"
                                  style={{ textAlign: "justify" }}
                                >
                                  {renderHighlightedText(shownText, evidenceKeywords)}
                                </div>
                                {needsPreview ? (
                                  <button
                                    type="button"
                                    onClick={() => toggleEvidenceExpand(evidenceId)}
                                    className="mt-2 rounded border border-ink/20 bg-white px-2 py-1 text-[11px] text-slate-700"
                                  >
                                    {isExpanded ? "收起段落" : "展开完整段落"}
                                  </button>
                                ) : null}
                              </>
                            );
                          })()}
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div>
                  <p className="mb-1 text-xs font-semibold">邻居节点</p>
                  {nodeDetail.neighbors.length === 0 ? (
                    <p className="text-xs opacity-70">暂无邻居。</p>
                  ) : (
                    <div className="space-y-1">
                      {nodeDetail.neighbors.slice(0, 20).map((nb) => (
                        <div key={`${nb.id}-${nb.edge_type}`} className="rounded border border-ink/10 bg-white px-2 py-1 text-xs">
                          <p className="font-medium break-words">{nb.label}</p>
                          <p className="opacity-70">
                            {nb.type} · {nb.edge_type} · conf {Number(nb.confidence || 0).toFixed(2)}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ) : null}
          </aside>
        </>
      ) : null}
    </div>
  );
}
