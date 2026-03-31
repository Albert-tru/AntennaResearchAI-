"use client";

import { useMemo, useState } from "react";

import GraphPanel from "../src/components/GraphPanel";
import { ask, openAskStream, type AskResponse, type RetrievalTraceStep } from "../src/lib/api";

function labelOfStage(step: RetrievalTraceStep): string {
  const stage = String(step.stage || "");
  if (stage === "router") return "路由判定";
  if (stage === "rag_retrieve") return "RAG检索";
  if (stage === "graph_retrieve") return "图谱检索(含融合)";
  if (stage === "tool") return "工具调用";
  return stage || "unknown";
}

function summarizeStep(step: RetrievalTraceStep): string {
  const stage = String(step.stage || "");
  if (stage === "router") {
    const route = String(step.route || "rag");
    const conf = Number(step.confidence ?? 0);
    const reason = String(step.reason || "");
    return `route=${route}, confidence=${Number.isFinite(conf) ? conf.toFixed(2) : "0.00"}, reason=${reason}`;
  }
  if (stage === "rag_retrieve") {
    const hits = Number(step.hits ?? 0);
    const topSources = Array.isArray(step.top_sources) ? step.top_sources.slice(0, 3).join("; ") : "-";
    return `hits=${hits}, sources=${topSources}`;
  }
  if (stage === "graph_retrieve") {
    const hits = Number(step.hits ?? 0);
    const ragHits = Number((step as any).rag_hits ?? 0);
    const fusedHits = Number((step as any).fused_hits ?? 0);
    return `graph_hits=${hits}, rag_hits=${ragHits}, fused_hits=${fusedHits}`;
  }
  if (stage === "tool") {
    return `tool=${String((step as any).tool || "unknown")}, status=${String((step as any).status || "ok")}`;
  }
  return JSON.stringify(step);
}

function compactName(source: string): string {
  if (source.length <= 44) return source;
  return `${source.slice(0, 20)}...${source.slice(-18)}`;
}

export default function HomePage() {
  const [query, setQuery] = useState("");
  const [graphQuery, setGraphQuery] = useState("");
  const [graphFocus, setGraphFocus] = useState("antenna");
  const [answer, setAnswer] = useState("");
  const [route, setRoute] = useState("-");
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [trace, setTrace] = useState<RetrievalTraceStep[]>([]);
  const [citations, setCitations] = useState<AskResponse["citations"]>([]);
  const [showAllCitations, setShowAllCitations] = useState(false);
  const [loading, setLoading] = useState(false);

  const canSubmit = useMemo(() => query.trim().length > 0 && !loading, [query, loading]);
  const canGraphSearch = useMemo(() => graphQuery.trim().length > 0, [graphQuery]);
  const visibleCitations = showAllCitations ? citations : citations.slice(0, 3);

  const onAsk = async () => {
    const q = query.trim();
    if (!q) return;

    setLoading(true);
    setShowAllCitations(false);
    try {
      const res = await ask(q);
      const conf = Number(res.route_confidence ?? 0);
      setRoute(`${res.route ?? "rag"} (${Number.isFinite(conf) ? conf.toFixed(2) : "0.00"})`);
      setAnswer(res.answer || "未返回答案");
      setElapsedMs(typeof res.elapsed_ms === "number" ? res.elapsed_ms : null);
      setTrace(Array.isArray(res.retrieval_trace) ? res.retrieval_trace : []);
      setCitations(Array.isArray(res.citations) ? res.citations : []);
      setGraphQuery(q);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setRoute("error");
      setAnswer(`请求失败：${msg}`);
      setTrace([]);
      setCitations([]);
      setElapsedMs(null);
    } finally {
      setLoading(false);
    }
  };

  const onStream = () => {
    const q = query.trim();
    if (!q) return;

    const src = openAskStream(q);
    setAnswer("");
    setLoading(true);
    setTrace([{ stage: "stream", note: "流式模式仅显示token，不包含完整retrieval_trace。" }]);
    setCitations([]);
    setElapsedMs(null);
    setShowAllCitations(false);

    src.addEventListener("meta", (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent).data);
        const conf = Number(data?.route_confidence ?? 0);
        setRoute(`${data?.route ?? "rag"} (${Number.isFinite(conf) ? conf.toFixed(2) : "0.00"})`);
      } catch {
        setRoute("stream");
      }
    });

    src.addEventListener("token", (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent).data);
        const token = typeof data?.token === "string" ? data.token : "";
        if (token) {
          setAnswer((prev) => `${prev} ${token}`.trim());
        }
      } catch {
        // Ignore malformed token frame to avoid crashing UI.
      }
    });

    src.addEventListener("done", () => {
      setLoading(false);
      setGraphQuery(q);
      src.close();
    });

    src.onerror = () => {
      setLoading(false);
      src.close();
      setAnswer((prev) => prev || "流式请求失败，请稍后重试。");
    };
  };

  return (
    <main className="mx-auto max-w-7xl px-6 py-8">
      <h1 className="text-3xl font-bold">探地雷达 / 钻孔天线知识图谱工作台</h1>
      <p className="mt-2 text-sm opacity-80">知识图谱检索为主，问答生成为辅；支持天线/频段实体高亮。</p>

      <section className="mt-6 rounded-2xl border border-ink/20 bg-white/75 p-5">
        <div className="grid gap-3 md:grid-cols-[1fr_auto_auto] md:items-end">
          <label className="text-sm">
            图谱检索
            <input
              value={graphQuery}
              onChange={(e) => setGraphQuery(e.target.value)}
              className="mt-1 w-full rounded-lg border border-ink/20 bg-white px-3 py-2"
              placeholder="例如：Vivaldi 天线在 500MHz 的关系"
            />
          </label>

          <label className="text-sm">
            高亮模式
            <select
              value={graphFocus}
              onChange={(e) => setGraphFocus(e.target.value)}
              className="mt-1 rounded-lg border border-ink/20 bg-white px-3 py-2"
            >
              <option value="antenna">天线节点</option>
              <option value="frequency">频段节点</option>
              <option value="scenario">场景节点</option>
              <option value="directivity">指向性节点</option>
              <option value="technique">技术手段节点</option>
              <option value="performance">性能指标节点</option>
              <option value="entity">所有实体</option>
              <option value="">自动</option>
            </select>
          </label>

          <button
            onClick={() => setGraphQuery((v) => v.trim())}
            disabled={!canGraphSearch}
            className="rounded-lg bg-coral px-4 py-2 text-white disabled:opacity-40"
          >
            刷新图谱
          </button>
        </div>

        <div className="mt-4">
          <GraphPanel query={graphQuery} focusType={graphFocus} />
        </div>
      </section>

      <section className="mt-6 grid gap-6 lg:grid-cols-[1.2fr_1fr]">
        <div className="rounded-2xl border border-ink/20 bg-white/70 p-5">
          <label className="mb-2 block text-sm">辅助问答输入</label>
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            rows={4}
            className="w-full rounded-xl border border-ink/20 p-3"
            placeholder="例如：请比较1GHz与500MHz钻孔天线在穿透深度上的差异"
          />
          <div className="mt-3 flex gap-3">
            <button onClick={onAsk} disabled={!canSubmit} className="rounded-lg bg-mint px-4 py-2 text-white disabled:opacity-40">
              普通问答
            </button>
            <button onClick={onStream} disabled={!canSubmit} className="rounded-lg bg-[#1d4f8f] px-4 py-2 text-white disabled:opacity-40">
              流式问答
            </button>
          </div>
          <p className="mt-3 text-sm">当前路由: {route}</p>
          <p className="mt-1 text-xs opacity-70">总耗时: {elapsedMs ? `${Math.round(elapsedMs)} ms` : "-"}</p>
        </div>

        <div className="rounded-2xl border border-ink/20 bg-white/70 p-5">
          <h2 className="mb-2 text-lg font-semibold">回答</h2>
          <div className="min-h-40 whitespace-pre-wrap rounded-lg bg-white/80 p-3 text-sm">
            {loading ? "正在生成..." : answer || "暂无结果"}
          </div>
        </div>
      </section>

      <section className="mt-6 rounded-2xl border border-ink/20 bg-white/70 p-5">
        <h2 className="mb-3 text-lg font-semibold">检索过程与引用</h2>
        <div className="grid gap-3">
          {trace.length === 0 ? (
            <p className="text-sm opacity-70">暂无检索轨迹，先提交一个问题。</p>
          ) : (
            trace.map((step, idx) => (
              <div key={`${String(step.stage)}-${idx}`} className="rounded-lg border border-ink/15 bg-white/80 p-3">
                <p className="text-sm font-semibold">{idx + 1}. {labelOfStage(step)}</p>
                <p className="mt-1 break-words text-xs opacity-80">{summarizeStep(step)}</p>
              </div>
            ))
          )}
        </div>

        <div className="mt-4 flex items-center justify-between">
          <h3 className="text-sm font-semibold">引用片段（{citations.length}）</h3>
          {citations.length > 3 ? (
            <button
              type="button"
              onClick={() => setShowAllCitations((v) => !v)}
              className="rounded-md border border-ink/20 bg-white/80 px-3 py-1 text-xs"
            >
              {showAllCitations ? "收起" : `展开全部 ${citations.length} 条`}
            </button>
          ) : null}
        </div>

        <div className="mt-2 grid gap-2">
          {citations.length === 0 ? (
            <p className="text-xs opacity-70">暂无引用。</p>
          ) : (
            visibleCitations.map((c, idx) => (
              <div key={`${c.chunk_id}-${idx}`} className="rounded-md border border-ink/10 bg-white/80 p-2 text-xs">
                <p>#{idx + 1} {compactName(c.source)}</p>
                <p className="opacity-70">chunk: {c.chunk_id}</p>
              </div>
            ))
          )}
        </div>
      </section>
    </main>
  );
}
