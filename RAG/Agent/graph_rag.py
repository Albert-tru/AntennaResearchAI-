"""Lightweight local GraphRAG utilities."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

try:
    import networkx as nx
except Exception:  # noqa: BLE001
    nx = None


TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{2,}|[\u4e00-\u9fff]{2,}")


def _extract_entities(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall((text or "").lower())
    blocked = {"以及", "如果", "根据", "用于", "通过", "一个", "进行"}
    return [t for t in tokens if t not in blocked]


@dataclass
class LocalGraphRAG:
    """Graph-based context expansion over retrieved chunks.

    Graph is constructed from chunk/entity relations at retrieval time. This gives
    a deterministic GraphRAG signal without introducing heavy infra dependencies.
    """

    _adj: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    _node_hits: dict[str, dict[str, Any]] = field(default_factory=dict)
    _graph: Any = None

    def _reset(self) -> None:
        self._adj.clear()
        self._node_hits.clear()
        if nx is not None:
            self._graph = nx.Graph()
        else:
            self._graph = None

    def _add_edge(self, a: str, b: str) -> None:
        if not a or not b or a == b:
            return
        self._adj[a].add(b)
        self._adj[b].add(a)
        if self._graph is not None:
            self._graph.add_edge(a, b)

    def build_from_hits(self, hits: list[dict[str, Any]]) -> None:
        self._reset()
        for hit in hits:
            chunk_id = str(hit.get("chunk_id", hit.get("id", "unknown_chunk")))
            self._node_hits[chunk_id] = hit
            entities = _extract_entities(str(hit.get("text", "")))[:24]
            for ent in entities:
                self._add_edge(chunk_id, ent)

            # Link nearby chunks from same source to preserve local topology.
            source = str(hit.get("source", ""))
            if source:
                src_node = f"src::{source}"
                self._add_edge(src_node, chunk_id)

    def _expand(self, seeds: set[str], hops: int) -> set[str]:
        visited = set(seeds)
        frontier = set(seeds)
        for _ in range(max(1, hops)):
            nxt: set[str] = set()
            for node in frontier:
                nxt.update(self._adj.get(node, set()))
            nxt -= visited
            if not nxt:
                break
            visited.update(nxt)
            frontier = nxt
        return visited

    def retrieve(
        self,
        query: str,
        base_hits: list[dict[str, Any]],
        top_k: int = 8,
        hops: int = 1,
    ) -> list[dict[str, Any]]:
        if not base_hits:
            return []

        self.build_from_hits(base_hits)
        query_entities = set(_extract_entities(query))
        expanded = self._expand(query_entities, hops=hops) if query_entities else set()

        scored: list[dict[str, Any]] = []
        for rank, hit in enumerate(base_hits, start=1):
            chunk_id = str(hit.get("chunk_id", hit.get("id", "unknown_chunk")))
            text_entities = set(_extract_entities(str(hit.get("text", ""))))
            overlap = len(text_entities & query_entities)

            # Combine graph signal + lexical overlap + base ranking prior.
            graph_bonus = 0.25 if chunk_id in expanded else 0.0
            overlap_bonus = 0.12 * overlap
            rank_prior = 1.0 / (10.0 + rank)
            score = graph_bonus + overlap_bonus + rank_prior

            merged = dict(hit)
            merged["channel"] = "graph"
            merged["graph_hops"] = hops
            merged["matched_entities"] = sorted(text_entities & query_entities)
            merged["graph_score"] = score
            scored.append(merged)

        scored.sort(key=lambda x: float(x.get("graph_score", 0.0)), reverse=True)
        final_hits = scored[:top_k]
        for i, item in enumerate(final_hits, start=1):
            item["rank"] = i
            item["score"] = float(item.get("graph_score", item.get("score", 0.0)))
        return final_hits
