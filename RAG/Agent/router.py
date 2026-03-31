"""Query routing for multi-agent workflow."""

from __future__ import annotations

from dataclasses import dataclass

from .query_parser import (
    extract_antennas_from_query,
    extract_directivities_from_query,
    extract_frequencies_from_query,
    extract_metrics_from_query,
    extract_scenarios_from_query,
    extract_techniques_from_query,
)


@dataclass
class RouterDecision:
    route: str
    confidence: float
    reason: str
    matched_keywords: list[str]


class QueryRouter:
    """Keyword + entity-aware intent router for RAG/Graph/Tool branches."""

    def __init__(self) -> None:
        self.tool_keywords = (
            "计算",
            "换算",
            "单位",
            "阻抗",
            "波长",
            "wavelength",
            "s11",
            "增益",
            "频率对应",
            "增益对应",
            "s11对应",
            "estimate",
            "calculate",
            "convert",
            "optuna",
            "优化",
        )
        self.graph_keywords = (
            "关系",
            "图谱",
            "关联",
            "演化",
            "network",
            "graph",
            "实体",
            "链路",
            "引用网络",
            "知识图",
            "分类",
            "属于",
        )

    def _keyword_hits(self, text: str, keywords: tuple[str, ...]) -> list[str]:
        return [k for k in keywords if k in text]

    def route_query(self, query: str) -> RouterDecision:
        text = (query or "").strip().lower()
        if not text:
            return RouterDecision(route="rag", confidence=0.2, reason="empty_query_default_to_rag", matched_keywords=[])

        tool_hits = self._keyword_hits(text, self.tool_keywords)
        graph_hits = self._keyword_hits(text, self.graph_keywords)

        freq_hits = extract_frequencies_from_query(text)
        antenna_hits = extract_antennas_from_query(text)
        scenario_hits = extract_scenarios_from_query(text)
        directivity_hits = extract_directivities_from_query(text)
        technique_hits = extract_techniques_from_query(text)
        metric_hits = extract_metrics_from_query(text)
        entity_hits = freq_hits + antenna_hits + scenario_hits + directivity_hits + technique_hits + metric_hits

        relation_words = (
            "关系",
            "关联",
            "对比",
            "比较",
            "影响",
            "分类",
            "属于",
            "提升",
            "优化",
            "tradeoff",
            "compare",
            "versus",
            "vs",
        )
        has_relation_intent = any(w in text for w in relation_words)

        has_wavelength_intent = ("波长" in text) or ("wavelength" in text)
        if freq_hits and has_wavelength_intent:
            return RouterDecision(
                route="tool",
                confidence=0.95,
                reason="frequency_wavelength_direct_tool_rule",
                matched_keywords=freq_hits + ["波长" if "波长" in text else "wavelength"],
            )

        if tool_hits and len(tool_hits) >= len(graph_hits):
            confidence = min(0.98, 0.60 + 0.10 * len(tool_hits))
            return RouterDecision(route="tool", confidence=confidence, reason="matched_tool_keywords", matched_keywords=tool_hits)

        if graph_hits or (entity_hits and (has_relation_intent or len(entity_hits) >= 2)):
            confidence = min(0.96, 0.60 + 0.06 * (len(graph_hits) + len(entity_hits)))
            return RouterDecision(
                route="graph",
                confidence=confidence,
                reason="entity_or_graph_relationship_query",
                matched_keywords=graph_hits + entity_hits,
            )

        if entity_hits:
            return RouterDecision(
                route="rag",
                confidence=0.72,
                reason="single_entity_precision_query",
                matched_keywords=entity_hits,
            )

        return RouterDecision(route="rag", confidence=0.65, reason="default_rag_path", matched_keywords=[])

    def route(self, query: str) -> str:
        return self.route_query(query).route
