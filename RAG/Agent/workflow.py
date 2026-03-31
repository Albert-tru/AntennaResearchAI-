"""LangGraph workflow for multi-agent RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.graph import END, StateGraph

from .agent_tools import GraphRetriever, ToolRunner
from .nodes import (
    RAGState,
    make_graph_retrieve_node,
    make_preprocess_node,
    make_retrieve_node,
    make_router_node,
    make_synthesis_node,
    make_tool_node,
)
from .router import QueryRouter


@dataclass
class Runtime:
    retriever: object
    llm_client: object
    top_k: int = 8
    graph_top_k: int = 8
    graph_hops: int = 1
    max_context_chars: int = 2500
    per_chunk_chars: int = 450


def build_workflow(runtime: Runtime):
    graph = StateGraph(RAGState)

    router = QueryRouter()
    graph_retriever = GraphRetriever(base_retriever=runtime.retriever, hops=runtime.graph_hops)
    tool_runner = ToolRunner()

    graph.add_node("preprocess", make_preprocess_node())
    graph.add_node("router", make_router_node(router))
    graph.add_node(
        "rag_retrieve",
        make_retrieve_node(
            runtime.retriever,
            top_k=runtime.top_k,
            max_context_chars=runtime.max_context_chars,
            per_chunk_chars=runtime.per_chunk_chars,
        ),
    )
    graph.add_node(
        "graph_retrieve",
        make_graph_retrieve_node(
            graph_retriever,
            rag_retriever=runtime.retriever,
            top_k=runtime.graph_top_k,
            max_context_chars=runtime.max_context_chars,
            per_chunk_chars=runtime.per_chunk_chars,
        ),
    )
    graph.add_node("tool", make_tool_node(tool_runner))
    graph.add_node("synthesis", make_synthesis_node(runtime.llm_client))

    graph.set_entry_point("preprocess")
    graph.add_edge("preprocess", "router")

    def _route(state: RAGState) -> str:
        route = (state.get("route") or "rag").lower()
        if route == "tool":
            return "tool"
        if route == "graph":
            return "graph"
        return "rag"

    graph.add_conditional_edges(
        "router",
        _route,
        {
            "rag": "rag_retrieve",
            "graph": "graph_retrieve",
            "tool": "tool",
        },
    )

    graph.add_edge("rag_retrieve", "synthesis")
    graph.add_edge("graph_retrieve", "synthesis")
    graph.add_edge("tool", "synthesis")
    graph.add_edge("synthesis", END)
    return graph.compile()
