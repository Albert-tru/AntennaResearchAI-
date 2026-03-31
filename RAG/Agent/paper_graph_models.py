"""
Paper Graph Data Models & Storage (Ontology-extended MVP)

This module provides:
1) Typed nodes for Paper/Chunk/FrequencyBand/AntennaType/Scenario/Directivity/Technique/PerformanceMetric
2) In-memory graph storage with adjacency lists
3) Query APIs that can return chapter/paragraph evidence
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class NodeType(str, Enum):
    PAPER = "Paper"
    CHUNK = "Chunk"
    FREQUENCY_BAND = "FrequencyBand"
    ANTENNA_TYPE = "AntennaType"
    SCENARIO = "Scenario"
    DIRECTIVITY = "Directivity"
    TECHNIQUE = "Technique"
    PERFORMANCE_METRIC = "PerformanceMetric"


class EdgeType(str, Enum):
    # Document topology
    CONTAINS = "CONTAINS"                  # Paper -> Chunk
    FROM_PAPER = "FROM_PAPER"              # Paper -> Entity

    # Mention/evidence
    MENTIONS = "MENTIONS"                  # Chunk -> Entity
    EVIDENCE_OF = "EVIDENCE_OF"            # Chunk -> Any ontology entity

    # Ontology semantics
    USES = "USES"                          # Antenna/Chunk -> Technique
    WORKS_AT = "WORKS_AT"                  # Antenna/Chunk -> FrequencyBand
    IMPROVES = "IMPROVES"                  # Technique/Chunk -> PerformanceMetric
    BELONGS_TO = "BELONGS_TO"              # Antenna/Chunk -> Scenario/Directivity

    # Backward-compatible aliases
    HAS_SCENARIO = "HAS_SCENARIO"
    HAS_DIRECTIVITY = "HAS_DIRECTIVITY"


@dataclass
class Paper:
    id: str
    title: str
    authors: list[str]
    year: int
    venue: str
    doi: Optional[str] = None
    filepath: Optional[str] = None
    total_pages: int = 1
    created_at: datetime = field(default_factory=datetime.now)
    extracted_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        data["extracted_at"] = self.extracted_at.isoformat()
        return data


@dataclass
class Chunk:
    id: str
    paper_id: str
    page_start: int
    page_end: int
    text: str
    source: str
    chunk_index: int = 0
    section_title: str = "Unknown"
    paragraph_index: int = 0
    contains_formula: bool = False
    contains_image: bool = False
    formula_placeholders: list[str] = field(default_factory=list)
    image_placeholders: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class FrequencyBand:
    id: str
    name: str
    min_mhz: float
    max_mhz: float
    unit: str = "MHz"
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class AntennaType:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    frequency_range: tuple[float, float] = (0.0, 30000.0)
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class Scenario:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class Directivity:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class Technique:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class PerformanceMetric:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    unit: str = ""
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass
class Edge:
    id: str
    source_id: str
    target_id: str
    edge_type: EdgeType
    attributes: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["edge_type"] = self.edge_type.value
        data["created_at"] = self.created_at.isoformat()
        return data


class PaperGraph:
    """In-memory paper ontology graph with evidence-aware retrieval."""

    def __init__(self):
        self.papers: dict[str, Paper] = {}
        self.chunks: dict[str, Chunk] = {}
        self.freq_bands: dict[str, FrequencyBand] = {}
        self.antenna_types: dict[str, AntennaType] = {}
        self.scenarios: dict[str, Scenario] = {}
        self.directivities: dict[str, Directivity] = {}
        self.techniques: dict[str, Technique] = {}
        self.metrics: dict[str, PerformanceMetric] = {}

        self.edges: dict[str, Edge] = {}
        self.adjacency: dict[str, list[str]] = {}
        self.reverse_adjacency: dict[str, list[str]] = {}

    def _touch_node(self, node_id: str) -> None:
        self.adjacency.setdefault(node_id, [])
        self.reverse_adjacency.setdefault(node_id, [])

    # ---------- Node CRUD ----------
    def add_paper(self, paper: Paper) -> None:
        self.papers[paper.id] = paper
        self._touch_node(paper.id)

    def add_chunk(self, chunk: Chunk) -> None:
        self.chunks[chunk.id] = chunk
        self._touch_node(chunk.id)

    def add_freq_band(self, freq: FrequencyBand) -> None:
        self.freq_bands[freq.id] = freq
        self._touch_node(freq.id)

    def add_antenna_type(self, antenna: AntennaType) -> None:
        self.antenna_types[antenna.id] = antenna
        self._touch_node(antenna.id)

    def add_scenario(self, scenario: Scenario) -> None:
        self.scenarios[scenario.id] = scenario
        self._touch_node(scenario.id)

    def add_directivity(self, directivity: Directivity) -> None:
        self.directivities[directivity.id] = directivity
        self._touch_node(directivity.id)

    def add_technique(self, technique: Technique) -> None:
        self.techniques[technique.id] = technique
        self._touch_node(technique.id)

    def add_metric(self, metric: PerformanceMetric) -> None:
        self.metrics[metric.id] = metric
        self._touch_node(metric.id)

    def list_freq_bands(self) -> list[FrequencyBand]:
        return list(self.freq_bands.values())

    def list_antenna_types(self) -> list[AntennaType]:
        return list(self.antenna_types.values())

    def list_scenarios(self) -> list[Scenario]:
        return list(self.scenarios.values())

    def list_directivities(self) -> list[Directivity]:
        return list(self.directivities.values())

    def list_techniques(self) -> list[Technique]:
        return list(self.techniques.values())

    def list_metrics(self) -> list[PerformanceMetric]:
        return list(self.metrics.values())

    # ---------- Edge CRUD ----------
    def add_edge(self, edge: Edge) -> None:
        self.edges[edge.id] = edge
        self._touch_node(edge.source_id)
        self._touch_node(edge.target_id)
        self.adjacency[edge.source_id].append(edge.id)
        self.reverse_adjacency[edge.target_id].append(edge.id)

    def get_edges_to(self, node_id: str) -> list[Edge]:
        return [self.edges[eid] for eid in self.reverse_adjacency.get(node_id, []) if eid in self.edges]

    # ---------- Query ----------
    def query_by_entities(
        self,
        freq_band_ids: list[str] | None = None,
        antenna_type_ids: list[str] | None = None,
        scenario_ids: list[str] | None = None,
        directivity_ids: list[str] | None = None,
        technique_ids: list[str] | None = None,
        metric_ids: list[str] | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Return evidence chunks ranked by matched ontology entities."""
        freq_band_ids = freq_band_ids or []
        antenna_type_ids = antenna_type_ids or []
        scenario_ids = scenario_ids or []
        directivity_ids = directivity_ids or []
        technique_ids = technique_ids or []
        metric_ids = metric_ids or []

        chunk_scores: dict[str, float] = {}
        chunk_reasons: dict[str, list[str]] = {}

        def _score_targets(target_ids: list[str], reason: str) -> None:
            for tid in target_ids:
                for edge in self.get_edges_to(tid):
                    if edge.source_id not in self.chunks:
                        continue
                    confidence = float(edge.attributes.get("confidence", 0.75))
                    chunk_scores[edge.source_id] = chunk_scores.get(edge.source_id, 0.0) + confidence
                    chunk_reasons.setdefault(edge.source_id, []).append(reason)

        _score_targets(freq_band_ids, "frequency")
        _score_targets(antenna_type_ids, "antenna")
        _score_targets(scenario_ids, "scenario")
        _score_targets(directivity_ids, "directivity")
        _score_targets(technique_ids, "technique")
        _score_targets(metric_ids, "performance")

        ranked = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        out: list[dict[str, Any]] = []
        for chunk_id, score in ranked:
            c = self.chunks[chunk_id]
            out.append(
                {
                    "chunk_id": c.id,
                    "paper_id": c.paper_id,
                    "source": c.source,
                    "text": c.text,
                    "score": score,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "section_title": c.section_title,
                    "paragraph_index": c.paragraph_index,
                    "evidence": {
                        "section_title": c.section_title,
                        "paragraph_index": c.paragraph_index,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                    },
                    "matched_dimensions": sorted(set(chunk_reasons.get(chunk_id, []))),
                }
            )
        return out

    # ---------- Persistence ----------
    def save(self, filepath: Path | str) -> None:
        path = Path(filepath)
        data = {
            "papers": {k: v.to_dict() for k, v in self.papers.items()},
            "chunks": {k: v.to_dict() for k, v in self.chunks.items()},
            "freq_bands": {k: v.to_dict() for k, v in self.freq_bands.items()},
            "antenna_types": {k: v.to_dict() for k, v in self.antenna_types.items()},
            "scenarios": {k: v.to_dict() for k, v in self.scenarios.items()},
            "directivities": {k: v.to_dict() for k, v in self.directivities.items()},
            "techniques": {k: v.to_dict() for k, v in self.techniques.items()},
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "edges": {k: v.to_dict() for k, v in self.edges.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    @classmethod
    def load(cls, filepath: Path | str) -> "PaperGraph":
        path = Path(filepath)
        data = json.loads(path.read_text(encoding="utf-8"))
        g = cls()

        for paper_data in data.get("papers", {}).values():
            paper_data["created_at"] = datetime.fromisoformat(paper_data["created_at"])
            paper_data["extracted_at"] = datetime.fromisoformat(paper_data["extracted_at"])
            g.add_paper(Paper(**paper_data))

        for chunk_data in data.get("chunks", {}).values():
            chunk_data["created_at"] = datetime.fromisoformat(chunk_data["created_at"])
            g.add_chunk(Chunk(**chunk_data))

        for freq_data in data.get("freq_bands", {}).values():
            freq_data["created_at"] = datetime.fromisoformat(freq_data["created_at"])
            g.add_freq_band(FrequencyBand(**freq_data))

        for antenna_data in data.get("antenna_types", {}).values():
            antenna_data["created_at"] = datetime.fromisoformat(antenna_data["created_at"])
            g.add_antenna_type(AntennaType(**antenna_data))

        for scenario_data in data.get("scenarios", {}).values():
            scenario_data["created_at"] = datetime.fromisoformat(scenario_data["created_at"])
            g.add_scenario(Scenario(**scenario_data))

        for directivity_data in data.get("directivities", {}).values():
            directivity_data["created_at"] = datetime.fromisoformat(directivity_data["created_at"])
            g.add_directivity(Directivity(**directivity_data))

        for tech_data in data.get("techniques", {}).values():
            tech_data["created_at"] = datetime.fromisoformat(tech_data["created_at"])
            g.add_technique(Technique(**tech_data))

        for metric_data in data.get("metrics", {}).values():
            metric_data["created_at"] = datetime.fromisoformat(metric_data["created_at"])
            g.add_metric(PerformanceMetric(**metric_data))

        for edge_data in data.get("edges", {}).values():
            edge_data["edge_type"] = EdgeType(edge_data["edge_type"])
            edge_data["created_at"] = datetime.fromisoformat(edge_data["created_at"])
            g.add_edge(Edge(**edge_data))

        return g
