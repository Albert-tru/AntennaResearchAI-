"""LangGraph workflow for question -> retrieve -> generate."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.graph import END, StateGraph

from .nodes import RAGState, make_generate_node, make_preprocess_node, make_retrieve_node


@dataclass
class Runtime:
    retriever: object
    llm_client: object
    top_k: int = 8
    max_context_chars: int = 2500
    per_chunk_chars: int = 450


def build_workflow(runtime: Runtime):
    graph = StateGraph(RAGState)
    graph.add_node("preprocess", make_preprocess_node())
    graph.add_node(
        "retrieve",
        make_retrieve_node(
            runtime.retriever,
            top_k=runtime.top_k,
            max_context_chars=runtime.max_context_chars,
            per_chunk_chars=runtime.per_chunk_chars,
        ),
    )
    graph.add_node("generate", make_generate_node(runtime.llm_client))

    graph.set_entry_point("preprocess")
    graph.add_edge("preprocess", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
