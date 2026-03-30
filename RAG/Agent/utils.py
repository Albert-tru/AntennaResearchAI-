"""Utilities for source formatting and lightweight validation."""

from __future__ import annotations

from typing import Any


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def format_context(
    retrievals: list[dict[str, Any]],
    max_chars: int = 800,
    per_chunk_chars: int = 90,
) -> str:
    lines: list[str] = []
    used = 0
    for i, item in enumerate(retrievals, start=1):
        source = item.get("source", "unknown")
        chunk_id = item.get("chunk_id", "na")
        text = normalize_whitespace(str(item.get("text", "")))
        if per_chunk_chars > 0:
            text = text[:per_chunk_chars]
        segment = f"[{i}] {source}#{chunk_id}: {text}\n"
        if used + len(segment) > max_chars:
            break
        lines.append(segment)
        used += len(segment)
    return "\n".join(lines)


def extract_citations(retrievals: list[dict[str, Any]]) -> list[dict[str, str]]:
    citations: list[dict[str, str]] = []
    for i, item in enumerate(retrievals, start=1):
        citations.append(
            {
                "id": str(i),
                "source": str(item.get("source", "unknown")),
                "chunk_id": str(item.get("chunk_id", "na")),
            }
        )
    return citations
