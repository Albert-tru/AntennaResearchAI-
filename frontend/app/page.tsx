"use client";

import { useEffect, useRef, useState } from "react";

import GraphPanel from "../src/components/GraphPanel";
import { ask, checkHealth, openAskStream, type AskResponse, type RetrievalTraceStep } from "../src/lib/api";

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

function nowLabel(): string {
  return new Date().toLocaleTimeString();
}

export default function HomePage() {
  const [query, setQuery] = useState("");
  const [focusType, setFocusType] = useState("");
  const [graphInteractive, setGraphInteractive] = useState(true);
  const [answer, setAnswer] = useState("");
  const [route, setRoute] = useState("-");
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [trace, setTrace] = useState<RetrievalTraceStep[]>([]);
  const [citations, setCitations] = useState<AskResponse["citations"]>([]);
  const [showAllCitations, setShowAllCitations] = useState(false);
  const [loading, setLoading] = useState(false);
  const [backendReady, setBackendReady] = useState<boolean | null>(null);
  const [healthStage, setHealthStage] = useState("检测中...");
  const [requestStage, setRequestStage] = useState("等待提问");
  const [clickCount, setClickCount] = useState(0);
  const [globalPointerCount, setGlobalPointerCount] = useState(0);
  const [graphExpanded, setGraphExpanded] = useState(false);
  const [graphNativeFullscreen, setGraphNativeFullscreen] = useState(false);
  const uiVersion = "2026-03-31-qa-debug-v2";
  const queryInputRef = useRef<HTMLTextAreaElement | null>(null);
  const graphHostRef = useRef<HTMLDivElement | null>(null);

  const visibleCitations = showAllCitations ? citations : citations.slice(0, 3);

  const getCurrentQuery = () => {
    const fromState = query.trim();
    if (fromState) return fromState;
    return String(queryInputRef.current?.value || "").trim();
  };

  useEffect(() => {
    let alive = true;

    const probe = async () => {
      const ok = await checkHealth();
      if (!alive) return;
      setBackendReady(ok);
      setHealthStage(ok ? `后端健康检查通过 @ ${nowLabel()}` : `后端健康检查失败 @ ${nowLabel()}`);
    };

    probe();
    const timer = setInterval(probe, 8000);

    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const onGlobalPointer = () => setGlobalPointerCount((v) => v + 1);
    document.addEventListener("pointerdown", onGlobalPointer, true);
    return () => {
      document.removeEventListener("pointerdown", onGlobalPointer, true);
    };
  }, []);

  useEffect(() => {
    const onFullscreenChange = () => {
      setGraphNativeFullscreen(document.fullscreenElement === graphHostRef.current);
    };
    document.addEventListener("fullscreenchange", onFullscreenChange);
    return () => {
      document.removeEventListener("fullscreenchange", onFullscreenChange);
    };
  }, []);

  const disableGraphWhileQAActive = () => setGraphInteractive(false);
  const enableGraphWhenQALeaves = () => setGraphInteractive(true);

  const toggleGraphFullscreen = async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        return;
      }
      await graphHostRef.current?.requestFullscreen();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setRequestStage(`图谱全屏切换失败: ${msg}`);
    }
  };

  const onAsk = async () => {
    setClickCount((v) => v + 1);
    const q = getCurrentQuery();
    if (!q) {
      setRequestStage(`普通问答输入为空 @ ${nowLabel()}`);
      setAnswer("请先输入问题");
      return;
    }

    setRequestStage(`普通问答按钮已触发 @ ${nowLabel()}`);
    setLoading(true);
    setShowAllCitations(false);
    setAnswer("正在向后端请求，请稍候...");

    try {
      setRequestStage(`普通问答请求发送中 @ ${nowLabel()}`);
      const res = await ask(q);
      const conf = Number(res.route_confidence ?? 0);
      setRoute(`${res.route ?? "rag"} (${Number.isFinite(conf) ? conf.toFixed(2) : "0.00"})`);
      setAnswer(res.answer || "未返回答案");
      setElapsedMs(typeof res.elapsed_ms === "number" ? res.elapsed_ms : null);
      setTrace(Array.isArray(res.retrieval_trace) ? res.retrieval_trace : []);
      setCitations(Array.isArray(res.citations) ? res.citations : []);
      setBackendReady(true);
      setRequestStage(`普通问答收到响应 @ ${nowLabel()}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setRoute("error");
      setAnswer(`请求失败：${msg}`);
      setTrace([]);
      setCitations([]);
      setElapsedMs(null);
      setBackendReady(false);
      setRequestStage(`普通问答失败 @ ${nowLabel()}`);
    } finally {
      setLoading(false);
    }
  };

  const onStream = () => {
    setClickCount((v) => v + 1);
    const q = getCurrentQuery();
    if (!q) {
      setRequestStage(`流式问答输入为空 @ ${nowLabel()}`);
      setAnswer("请先输入问题");
      return;
    }

    setRequestStage(`流式问答按钮已触发 @ ${nowLabel()}`);
    const src = openAskStream(q);
    setAnswer("正在建立流式连接...");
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
        setBackendReady(true);
        setRequestStage(`流式问答已收到meta @ ${nowLabel()}`);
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
        // ignore malformed token frame
      }
    });

    src.addEventListener("done", () => {
      setLoading(false);
      src.close();
      setAnswer((prev) => prev || "流式完成，但未返回可显示内容。");
      setRequestStage(`流式问答完成 @ ${nowLabel()}`);
    });

    src.onerror = () => {
      setLoading(false);
      src.close();
      setBackendReady(false);
      setAnswer((prev) => prev || "流式请求失败，请稍后重试。");
      setRequestStage(`流式问答失败 @ ${nowLabel()}`);
    };
  };

  return (
    <main className="mx-auto max-w-[1500px] px-4 py-6 lg:px-6">
      <h1 className="text-3xl font-bold">探地雷达 / 钻孔天线知识工作台</h1>
      <p className="mt-2 text-sm opacity-80">RAG + 多 Agent 编排问答系统</p>
      <div className="mt-3 rounded-lg border border-ink/20 bg-white/70 px-3 py-2 text-sm">
        后端状态：{backendReady === null ? "检测中..." : backendReady ? "可用" : "不可用，请检查 backend 容器和 8000 端口"}
        <div className="mt-1 text-xs opacity-80">{healthStage}</div>
      <div className="mt-2 rounded-lg border border-ink/20 bg-white/70 px-3 py-2 text-xs">前端版本：{uiVersion}</div>
      </div>
      <div className="mt-2 rounded-lg border border-ink/20 bg-[#f8faf9] px-3 py-2 text-xs text-slate-700">请求阶段：{requestStage}</div>
      <div className="mt-2 rounded-lg border border-ink/20 bg-[#f8faf9] px-3 py-2 text-xs text-slate-700">按钮触发次数：{clickCount}</div>
      <div className="mt-2 rounded-lg border border-ink/20 bg-[#f8faf9] px-3 py-2 text-xs text-slate-700">全局点击捕获次数：{globalPointerCount}</div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setGraphExpanded((v) => !v)}
          className="rounded-lg border border-ink/25 bg-white/85 px-3 py-1.5 text-sm"
        >
          {graphExpanded ? "退出图谱放大" : "图谱放大模式"}
        </button>
        <button
          type="button"
          onClick={() => void toggleGraphFullscreen()}
          className="rounded-lg border border-ink/25 bg-[#0b69c7] px-3 py-1.5 text-sm text-white"
        >
          {graphNativeFullscreen ? "退出图谱全屏" : "图谱全屏"}
        </button>
        {graphExpanded ? (
          <span className="rounded-md bg-[#eaf2ff] px-2 py-1 text-xs text-[#1d4f8f]">
            放大模式已开启，右侧问答栏已收起
          </span>
        ) : null}
      </div>

      <section className={`mt-6 grid gap-6 ${graphExpanded ? "xl:grid-cols-1" : "xl:grid-cols-[minmax(0,1.45fr)_minmax(380px,0.95fr)]"}`}>
        <div ref={graphHostRef} className="min-w-0 relative z-0">
          <GraphPanel query={query} focusType={focusType} interactive={graphExpanded ? true : graphInteractive} />
        </div>

        <div
          className={graphExpanded ? "hidden" : "relative z-[120] space-y-6 pointer-events-auto"}
          onPointerEnter={disableGraphWhileQAActive}
          onPointerLeave={enableGraphWhenQALeaves}
          onFocusCapture={disableGraphWhileQAActive}
          onBlurCapture={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
              enableGraphWhenQALeaves();
            }
          }}
        >
          <div className="rounded-2xl border border-ink/20 bg-white/70 p-5">
            <label className="mb-2 block text-sm font-semibold">问题输入</label>
            <textarea
              ref={queryInputRef}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onInput={(e) => setQuery((e.target as HTMLTextAreaElement).value)}
              onKeyDown={(e) => {
                if (e.ctrlKey && e.key === "Enter") {
                  e.preventDefault();
                  void onAsk();
                }
              }}
              rows={4}
              className="w-full rounded-xl border border-ink/20 p-3"
              placeholder="例如：请比较1GHz与500MHz钻孔天线在穿透深度上的差异"
            />
            <div className="mt-3 flex gap-3">
              <button type="button" onClick={onAsk} className="rounded-lg bg-mint px-4 py-2 text-white">
                普通问答
              </button>
              <button
                type="button"
                onClick={onStream}
               
                className="rounded-lg bg-[#1d4f8f] px-4 py-2 text-white"
              >
                流式问答
              </button>
            </div>

            <div className="mt-3">
              <label className="mb-1 block text-xs font-semibold opacity-75">图谱聚焦类型（可选）</label>
              <select
                value={focusType}
                onChange={(e) => setFocusType(e.target.value)}
                className="w-full rounded-lg border border-ink/20 bg-white/90 p-2 text-sm"
              >
                <option value="">全部</option>
                <option value="antenna">天线</option>
                <option value="frequency">频段</option>
                <option value="scenario">场景</option>
                <option value="directivity">方向性</option>
                <option value="technique">技术</option>
                <option value="performance">性能</option>
                <option value="entity">实体</option>
              </select>
            </div>

            <p className="mt-3 text-sm">当前路由: {route}</p>
            <p className="mt-1 text-xs opacity-70">总耗时: {elapsedMs ? `${Math.round(elapsedMs)} ms` : "-"}</p>
          </div>

          <div className="rounded-2xl border border-ink/20 bg-white/70 p-5">
            <h2 className="mb-2 text-lg font-semibold">回答</h2>
            <div className="min-h-32 whitespace-pre-wrap rounded-lg bg-white/80 p-3 text-sm">{loading ? `正在生成...\n${answer}` : answer || "暂无结果"}</div>
          </div>

          <section className="rounded-2xl border border-ink/20 bg-white/70 p-5">
            <h2 className="mb-3 text-lg font-semibold">检索过程与引用</h2>
            <div className="grid gap-3">
              {trace.length === 0 ? (
                <p className="text-sm opacity-70">暂无检索轨迹，先提交一个问题。</p>
              ) : (
                trace.map((step, idx) => (
                  <div key={`${String(step.stage)}-${idx}`} className="rounded-lg border border-ink/15 bg-white/80 p-3">
                    <p className="text-sm font-semibold">
                      {idx + 1}. {labelOfStage(step)}
                    </p>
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
                    <p>
                      #{idx + 1} {compactName(c.source)}
                    </p>
                    <p className="opacity-70">chunk: {c.chunk_id}</p>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>
      </section>

      <button
        type="button"
        onClick={onAsk}
        className="fixed bottom-4 right-4 z-[9999] rounded-lg border border-ink/25 bg-[#1d4f8f] px-3 py-2 text-xs font-semibold text-white shadow-lg"
      >
        紧急触发问答
      </button>
    </main>
  );
}
