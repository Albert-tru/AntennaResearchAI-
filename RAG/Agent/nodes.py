"""LangGraph node implementations for minimal RAG flow."""

from __future__ import annotations

from typing import Any, TypedDict

from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from .utils import extract_citations, format_context


class RAGState(TypedDict, total=False):
    query: str
    retrievals: list[dict[str, Any]]
    context: str
    answer: str
    citations: list[dict[str, str]]


def make_preprocess_node():
    def _node(state: RAGState) -> RAGState:
        q = (state.get("query") or "").strip()
        return {"query": q}

    return _node


def make_retrieve_node(
    retriever,
    top_k: int = 8,
    max_context_chars: int = 2500,
    per_chunk_chars: int = 450,
):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        hits = retriever.retrieve(q, top_k_final=top_k)
        context = format_context(hits, max_chars=max_context_chars, per_chunk_chars=per_chunk_chars)
        citations = extract_citations(hits)
        return {"retrievals": hits, "context": context, "citations": citations}

    return _node


def make_generate_node(llm_client):
    def _node(state: RAGState) -> RAGState:
        q = state.get("query", "")
        context = state.get("context", "")

        if not context.strip():
            return {"answer": "根据当前资料无法确定。请先补充可检索文献或放宽检索条件。"}

        user_prompt = USER_PROMPT_TEMPLATE.format(query=q, context=context)
        answer = llm_client.chat(SYSTEM_PROMPT, user_prompt)
        return {"answer": answer}

    return _node
