"""LangGraph node implementations for multi-agent RAG flow."""

from __future__ import annotations

from typing import Any, TypedDict

from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from .utils import extract_citations, format_context


class RAGState(TypedDict, total=False):
    query: str
    route: str
    route_reason: str
    route_confidence: float
    route_keywords: list[str]
    retrievals: list[dict[str, Any]]
    graph_retrievals: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    retrieval_trace: list[dict[str, Any]]
    context: str
    answer: str
    citations: list[dict[str, str]]


def make_preprocess_node():
    def _node(state: RAGState) -> RAGState:
        q = (state.get("query") or "").strip()
        return {"query": q}

    return _node


def make_router_node(router):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        decision = router.route_query(q)
        trace = list(state.get("retrieval_trace") or [])
        trace.append(
            {
                "stage": "router",
                "route": decision.route,
                "confidence": decision.confidence,
                "reason": decision.reason,
                "keywords": decision.matched_keywords,
            }
        )
        return {
            "route": decision.route,
            "route_reason": decision.reason,
            "route_confidence": decision.confidence,
            "route_keywords": decision.matched_keywords,
            "retrieval_trace": trace,
        }

    return _node


def _ranked_fusion(rag_hits: list[dict[str, Any]], graph_hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Reciprocal-rank fusion over rag and graph candidates."""
    merged: dict[str, dict[str, Any]] = {}

    def _merge(hit: dict[str, Any], rank: int, channel: str) -> None:
        rid = str(hit.get("chunk_id", hit.get("id", "unknown")))
        if rid not in merged:
            merged[rid] = dict(hit)
            merged[rid]["fusion_channels"] = set([channel])
            merged[rid]["fusion_score"] = 0.0
        else:
            merged[rid]["fusion_channels"].add(channel)

        rrf = 1.0 / (50.0 + rank)
        channel_bonus = 0.04 if channel == "graph" else 0.02
        merged[rid]["fusion_score"] += rrf + channel_bonus

    for i, hit in enumerate(rag_hits, start=1):
        _merge(hit, i, "rag")
    for i, hit in enumerate(graph_hits, start=1):
        _merge(hit, i, "graph")

    fused = sorted(merged.values(), key=lambda x: float(x.get("fusion_score", 0.0)), reverse=True)[:top_k]
    for i, item in enumerate(fused, start=1):
        channels = item.get("fusion_channels", set())
        item["fusion_channels"] = sorted(channels) if isinstance(channels, set) else channels
        item["channel"] = "hybrid"
        item["rank"] = i
        item["score"] = float(item.get("fusion_score", 0.0))
    return fused


def make_retrieve_node(
    retriever,
    top_k: int = 8,
    max_context_chars: int = 2500,
    per_chunk_chars: int = 450,
):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        chapter_like = any(k in q for k in ["第", "章", "章节", "本章", "第几章"])
        dynamic_top_k = max(top_k, 12) if chapter_like else top_k
        dynamic_context_chars = int(max_context_chars * 1.4) if chapter_like else max_context_chars
        dynamic_per_chunk = int(per_chunk_chars * 1.35) if chapter_like else per_chunk_chars

        hits = retriever.retrieve(q, top_k_final=dynamic_top_k)
        context = format_context(hits, max_chars=dynamic_context_chars, per_chunk_chars=dynamic_per_chunk)
        citations = extract_citations(hits)

        trace = list(state.get("retrieval_trace") or [])
        trace.append(
            {
                "stage": "rag_retrieve",
                "hits": len(hits),
                "top_sources": [h.get("source", "unknown") for h in hits[:3]],
                "chapter_mode": chapter_like,
                "top_k_used": dynamic_top_k,
            }
        )

        return {
            "retrievals": hits,
            "context": context,
            "citations": citations,
            "retrieval_trace": trace,
        }

    return _node


def make_graph_retrieve_node(
    graph_retriever,
    rag_retriever,
    top_k: int = 8,
    max_context_chars: int = 2500,
    per_chunk_chars: int = 450,
):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        graph_hits = graph_retriever.retrieve(q, top_k=max(top_k, 10))
        rag_hits = rag_retriever.retrieve(q, top_k_final=max(top_k, 10))
        fused_hits = _ranked_fusion(rag_hits=rag_hits, graph_hits=graph_hits, top_k=top_k)

        context = format_context(fused_hits, max_chars=max_context_chars, per_chunk_chars=per_chunk_chars)
        citations = extract_citations(fused_hits)

        trace = list(state.get("retrieval_trace") or [])
        trace.append(
            {
                "stage": "graph_retrieve",
                "hits": len(graph_hits),
                "rag_hits": len(rag_hits),
                "fused_hits": len(fused_hits),
                "top_entities": [h.get("matched_entities", []) for h in graph_hits[:2]],
            }
        )

        return {
            "graph_retrievals": graph_hits,
            "retrievals": fused_hits,
            "context": context,
            "citations": citations,
            "retrieval_trace": trace,
        }

    return _node


def make_tool_node(tool_runner):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        result = tool_runner.run(q)
        tool_results = [result]
        tool_context = result.get("summary", "")

        trace = list(state.get("retrieval_trace") or [])
        trace.append(
            {
                "stage": "tool",
                "tool": result.get("tool", "unknown"),
                "status": result.get("status", "ok"),
            }
        )

        return {
            "tool_results": tool_results,
            "context": tool_context,
            "citations": [{"source": "tool", "chunk_id": str(result.get("tool", "unknown"))}],
            "retrieval_trace": trace,
        }

    return _node


def make_synthesis_node(llm_client):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        context = state.get("context", "")

        if not context.strip():
            return {"answer": "根据当前资料无法确定。请先补充可检索文献或放宽检索条件。"}

        user_prompt = USER_PROMPT_TEMPLATE.format(query=q, context=context)
        answer = llm_client.chat(SYSTEM_PROMPT, user_prompt)
        return {"answer": answer}

    return _node
