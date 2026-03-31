"use client";

import { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";

import { fetchGraph, type GraphNode, type GraphResponse } from "../lib/api";

const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), {
  ssr: false,
});

type ViewNode = GraphNode & {
  color: string;
  val: number;
};

type ViewLink = {
  source: string;
  target: string;
  color: string;
  width: number;
};

function nodeColor(type: string): string {
  if (type === "Paper") return "#1d4f8f";
  if (type === "Chunk") return "#26a269";
  if (type === "FrequencyBand") return "#ff8c42";
  if (type === "AntennaType") return "#d6336c";
  if (type === "Technique") return "#8c5cff";
  if (type === "PerformanceMetric") return "#c77d00";
  return "#7c7f8a";
}

export default function GraphPanel({ query, focusType }: { query: string; focusType: string }) {
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [error, setError] = useState("");
  const [showChunks, setShowChunks] = useState(false);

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
      if (showChunks) return true;
      if (t !== "Chunk") return true;
      return Boolean(n.highlighted);
    });

    const visibleIds = new Set(visibleNodes.map((n) => String(n.id)));

    const nodes: ViewNode[] = visibleNodes.map((n) => {
      const t = String(n.type || "Entity");
      const highlighted = Boolean(n.highlighted);
      return {
        ...n,
        type: t,
        color: nodeColor(t),
        val: highlighted ? 9 : t === "Paper" ? 8 : t === "Chunk" ? 6 : 6,
      };
    });

    const links: ViewLink[] = rawLinks
      .filter((l) => visibleIds.has(String(l.source)) && visibleIds.has(String(l.target)))
      .map((l) => {
        const source = String(l.source);
        const target = String(l.target);
        const connectedToHighlight = highlightedIds.has(source) || highlightedIds.has(target);
        return {
          source,
          target,
          color: connectedToHighlight ? "rgba(50,50,50,0.46)" : "rgba(150,150,150,0.2)",
          width: connectedToHighlight ? 2.8 : String(l.type || "") === "MENTIONS" ? 1.0 : 1.4,
        };
      });

    return { nodes, links };
  }, [graph, showChunks]);

  const chunkTotal = useMemo(() => {
    const rawNodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
    return rawNodes.filter((n) => String(n.type || "Entity") === "Chunk").length;
  }, [graph]);

  const antennas = graph?.query_entities?.antennas || [];
  const freqs = graph?.query_entities?.frequencies || [];
  const scenarios = graph?.query_entities?.scenarios || [];
  const directivities = graph?.query_entities?.directivities || [];
  const techniques = graph?.query_entities?.techniques || [];
  const metrics = graph?.query_entities?.metrics || [];

  return (
    <div className="rounded-2xl border border-ink/20 bg-white/85 p-3">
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
        <span className="rounded bg-black/10 px-2 py-1">Highlighted</span>
        <button
          type="button"
          onClick={() => setShowChunks((v) => !v)}
          className="rounded border border-ink/25 bg-white/85 px-2 py-1 text-xs"
        >
          {showChunks ? "隐藏 Chunk" : `显示 Chunk (${chunkTotal})`}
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

      {error ? <p className="mb-2 p-2 text-xs text-red-600">图谱加载失败: {error}</p> : null}

      <div className="h-[520px] rounded-lg bg-white/60">
        <ForceGraph2D
          graphData={viewGraph}
          nodeRelSize={4}
          linkColor={(l: any) => l.color || "rgba(130,130,130,0.32)"}
          linkWidth={(l: any) => l.width || 1}
          nodeColor={(n: any) => n.color}
          nodeVal={(n: any) => n.val}
          nodeLabel={(n: any) => `${String(n.type || "Node")}: ${String(n.label || n.id)}`}
          nodeCanvasObjectMode={() => "after"}
          nodeCanvasObject={(node: any, ctx: CanvasRenderingContext2D, globalScale: number) => {
            if (node.highlighted) {
              ctx.beginPath();
              ctx.arc(node.x, node.y, 7, 0, 2 * Math.PI, false);
              ctx.strokeStyle = "rgba(255, 193, 7, 0.95)";
              ctx.lineWidth = 2;
              ctx.stroke();
            }
            if (globalScale < 1.1) return;
            const label = String(node.label || node.id || "");
            const max = node.highlighted ? 26 : 18;
            const text = label.length > max ? `${label.slice(0, max)}...` : label;
            const fontSize = (node.highlighted ? 12 : 10) / globalScale;
            ctx.font = `${fontSize}px sans-serif`;
            ctx.fillStyle = node.highlighted ? "rgba(10,10,10,0.95)" : "rgba(38,38,38,0.72)";
            ctx.fillText(text, node.x + 4, node.y + 4);
          }}
        />
      </div>
    </div>
  );
}
