"""Paper graph builder with ontology extraction and evidence provenance."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from paper_graph_models import (
    AntennaType,
    Chunk,
    Directivity,
    Edge,
    EdgeType,
    FrequencyBand,
    Paper,
    PaperGraph,
    PerformanceMetric,
    Scenario,
    Technique,
)

logger = logging.getLogger(__name__)


class FrequencyBandExtractor:
    """Ontology extractor with rule-based core and optional semantic extension."""

    FREQ_PATTERNS = [
        (r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*(GHz|MHz)", "range"),
        (r"(\d+(?:\.\d+)?)\s*(GHz|MHz)", "single"),
        (r"(L-?Band|S-?Band|C-?Band|X-?Band|Ku-?Band|K-?Band|millimeter|mm-wave)", "named"),
    ]

    ANTENNA_PATTERNS = {
        "Vivaldi": ["拉夫双极子", "vivaldi", "ridged waveguide"],
        "单极子": ["monopole", "monopodal"],
        "偶极子": ["dipole", "偶极"],
        "螺旋": ["helical", "spiral"],
        "喇叭": ["horn", "喇叭天线"],
        "平面阵": ["planar array", "patch array"],
        "裂缝": ["slot antenna", "slotted"],
        "微带": ["microstrip", "微带"],
        "螺旋槽": ["helical slot", "螺旋槽"],
        "蝶形": ["bowtie", "butterfly antenna", "蝶形天线"],
    }

    SCENARIO_PATTERNS = {
        "钻孔天线": ["钻孔", "borehole", "井中", "井下"],
        "地面天线": ["地面", "ground", "surface", "地表"],
    }

    DIRECTIVITY_PATTERNS = {
        "全向天线": ["全向", "omnidirectional", "omni"],
        "定向天线": ["定向", "directional", "high gain beam", "beamforming"],
    }

    TECHNIQUE_PATTERNS = {
        "FSS": ["fss", "frequency selective surface", "频率选择表面"],
        "超材料": ["metamaterial", "超材料"],
        "铁氧体加载": ["ferrite", "铁氧体", "ferrite loading"],
        "背腔反射": ["back cavity", "背腔", "反射腔", "cavity backing"],
        "阻抗匹配": ["impedance matching", "阻抗匹配", "matching network"],
    }

    METRIC_PATTERNS = {
        "增益": ["gain", "增益"],
        "方向性": ["directivity", "方向性", "辐射方向"],
        "带宽": ["bandwidth", "带宽"],
        "S11": ["s11", "回波损耗", "return loss"],
    }

    def __init__(self):
        self.freq_bands_cache: dict[str, FrequencyBand] = {}
        self.antenna_types_cache: dict[str, AntennaType] = {}
        self.scenarios_cache: dict[str, Scenario] = {}
        self.directivities_cache: dict[str, Directivity] = {}
        self.techniques_cache: dict[str, Technique] = {}
        self.metrics_cache: dict[str, PerformanceMetric] = {}
        self._init_known_entities()

    def _init_known_entities(self) -> None:
        common_freqs = [
            ("100MHz", 100, 100),
            ("500MHz", 500, 500),
            ("1GHz", 1000, 1000),
            ("2GHz", 2000, 2000),
            ("5GHz", 5000, 5000),
            ("10GHz", 10000, 10000),
            ("1-10GHz", 1000, 10000),
        ]
        for name, min_mhz, max_mhz in common_freqs:
            fid = f"freq_{name.lower().replace(' ', '_').replace('-', '_')}"
            self.freq_bands_cache[fid] = FrequencyBand(id=fid, name=name, min_mhz=min_mhz, max_mhz=max_mhz)

        for name, aliases in self.ANTENNA_PATTERNS.items():
            aid = f"antenna_{name.lower().replace(' ', '_').replace('-', '_')}"
            self.antenna_types_cache[aid] = AntennaType(id=aid, name=name, aliases=aliases)

        for name, aliases in self.SCENARIO_PATTERNS.items():
            sid = f"scenario_{name.lower().replace(' ', '_')}"
            self.scenarios_cache[sid] = Scenario(id=sid, name=name, aliases=aliases)

        for name, aliases in self.DIRECTIVITY_PATTERNS.items():
            did = f"directivity_{name.lower().replace(' ', '_')}"
            self.directivities_cache[did] = Directivity(id=did, name=name, aliases=aliases)

        for name, aliases in self.TECHNIQUE_PATTERNS.items():
            tid = f"tech_{name.lower().replace(' ', '_').replace('-', '_')}"
            self.techniques_cache[tid] = Technique(id=tid, name=name, aliases=aliases)

        for name, aliases in self.METRIC_PATTERNS.items():
            mid = f"metric_{name.lower().replace(' ', '_')}"
            self.metrics_cache[mid] = PerformanceMetric(id=mid, name=name, aliases=aliases)

    def extract_frequency_bands(self, text: str, confidence_threshold: float = 0.70) -> list[tuple[FrequencyBand, float]]:
        results: list[tuple[FrequencyBand, float]] = []
        t = (text or "")
        t_lower = t.lower()

        for freq in self.freq_bands_cache.values():
            if freq.name.lower() in t_lower:
                results.append((freq, 0.95))
            for alias in freq.aliases:
                if alias.lower() in t_lower:
                    results.append((freq, 0.85))

        for pattern, ptype in self.FREQ_PATTERNS:
            for m in re.finditer(pattern, t, re.IGNORECASE):
                try:
                    if ptype == "range":
                        lo, hi, unit = m.groups()
                        unit = unit.upper()
                        lo_mhz = float(lo) * (1000 if unit == "GHZ" else 1)
                        hi_mhz = float(hi) * (1000 if unit == "GHZ" else 1)
                        name = f"{lo}-{hi}{unit}"
                        min_mhz, max_mhz = lo_mhz, hi_mhz
                    elif ptype == "single":
                        val, unit = m.groups()
                        unit = unit.upper()
                        mhz = float(val) * (1000 if unit == "GHZ" else 1)
                        name = f"{val}{unit}"
                        min_mhz = max_mhz = mhz
                    else:
                        name = m.group(1)
                        band_ranges = {"L-Band": (1, 2), "S-Band": (2, 4), "C-Band": (4, 8), "X-Band": (8, 12)}
                        lo, hi = band_ranges.get(name, (0, 30))
                        min_mhz, max_mhz = lo * 1000, hi * 1000

                    fid = f"freq_{name.lower().replace(' ', '_').replace('-', '_').replace('.', '')}"
                    if fid not in self.freq_bands_cache:
                        self.freq_bands_cache[fid] = FrequencyBand(id=fid, name=name, min_mhz=min_mhz, max_mhz=max_mhz)
                    results.append((self.freq_bands_cache[fid], 0.80))
                except Exception:  # noqa: BLE001
                    continue

        return self._dedupe_conf(results, confidence_threshold)

    def _extract_by_alias(self, text: str, cache: dict[str, object], confidence_threshold: float = 0.70) -> list[tuple[object, float]]:
        t = (text or "").lower()
        results: list[tuple[object, float]] = []
        for entity in cache.values():
            name = getattr(entity, "name", "")
            aliases = getattr(entity, "aliases", [])
            if name.lower() in t:
                results.append((entity, 0.95))
            for alias in aliases:
                if str(alias).lower() in t:
                    results.append((entity, 0.85))
        return self._dedupe_conf(results, confidence_threshold)

    @staticmethod
    def _dedupe_conf(items: list[tuple[object, float]], threshold: float) -> list[tuple[object, float]]:
        seen: set[str] = set()
        out: list[tuple[object, float]] = []
        for item, conf in items:
            item_id = getattr(item, "id", "")
            if conf < threshold or item_id in seen:
                continue
            seen.add(item_id)
            out.append((item, conf))
        return out

    def extract_antenna_types(self, text: str, confidence_threshold: float = 0.70) -> list[tuple[AntennaType, float]]:
        return self._extract_by_alias(text, self.antenna_types_cache, confidence_threshold)  # type: ignore[return-value]

    def extract_scenarios(self, text: str, confidence_threshold: float = 0.70) -> list[tuple[Scenario, float]]:
        return self._extract_by_alias(text, self.scenarios_cache, confidence_threshold)  # type: ignore[return-value]

    def extract_directivities(self, text: str, confidence_threshold: float = 0.70) -> list[tuple[Directivity, float]]:
        return self._extract_by_alias(text, self.directivities_cache, confidence_threshold)  # type: ignore[return-value]

    def extract_techniques(self, text: str, confidence_threshold: float = 0.70) -> list[tuple[Technique, float]]:
        return self._extract_by_alias(text, self.techniques_cache, confidence_threshold)  # type: ignore[return-value]

    def extract_metrics(self, text: str, confidence_threshold: float = 0.70) -> list[tuple[PerformanceMetric, float]]:
        return self._extract_by_alias(text, self.metrics_cache, confidence_threshold)  # type: ignore[return-value]


class PaperGraphBuilder:
    def __init__(self, papers_dir: Path, graph: Optional[PaperGraph] = None):
        self.papers_dir = papers_dir
        self.graph = graph or PaperGraph()
        self.extractor = FrequencyBandExtractor()
        self._paper_entity_edges_seen: set[tuple[str, str]] = set()

    def build_from_directory(self, pattern: str = "*.pdf") -> PaperGraph:
        pdf_files = list(self.papers_dir.glob(pattern))
        logger.info("Found %s PDF files in %s", len(pdf_files), self.papers_dir)

        for pdf_path in pdf_files:
            try:
                self._process_pdf(pdf_path)
            except Exception as exc:  # noqa: BLE001
                logger.error("Error processing %s: %s", pdf_path, exc)

        for freq in self.extractor.freq_bands_cache.values():
            self.graph.add_freq_band(freq)
        for antenna in self.extractor.antenna_types_cache.values():
            self.graph.add_antenna_type(antenna)
        for scenario in self.extractor.scenarios_cache.values():
            self.graph.add_scenario(scenario)
        for directivity in self.extractor.directivities_cache.values():
            self.graph.add_directivity(directivity)
        for tech in self.extractor.techniques_cache.values():
            self.graph.add_technique(tech)
        for metric in self.extractor.metrics_cache.values():
            self.graph.add_metric(metric)

        return self.graph

    def _split_paragraphs(self, text: str) -> list[str]:
        parts = [p.strip() for p in re.split(r"\n\s*\n+", text or "") if p.strip()]
        if parts:
            return parts
        fallback = [s.strip() for s in re.split(r"(?<=[。.!?])\s+", text or "") if s.strip()]
        return fallback if fallback else [text.strip()] if text.strip() else []

    def _infer_section_title(self, text: str, fallback: str = "Unknown") -> str:
        for line in (text or "").splitlines()[:12]:
            candidate = line.strip()
            if not candidate:
                continue
            if re.match(r"^(\d+(?:\.\d+)*)\s+", candidate):
                return candidate[:120]
            if re.match(r"^(chapter|section)\s+\d+", candidate, re.IGNORECASE):
                return candidate[:120]
            if len(candidate) <= 80 and candidate.upper() == candidate and len(candidate.split()) <= 12:
                return candidate[:120]
        return fallback

    def _extract_media_placeholders(self, text: str) -> tuple[list[str], list[str]]:
        raw = text or ""

        formula_matches: list[str] = []
        image_matches: list[str] = []

        formula_patterns = [
            r"(?:式|公式)\s*[（(]?\d+[)）]?",
            r"(?:Eq\.?|Equation)\s*[（(]?\d+[)）]?",
            r"\$[^$\n]{1,160}\$",
            r"\\(?:frac|sum|int|sqrt|alpha|beta|gamma|theta|lambda|mu|sigma|omega)\b",
        ]
        image_patterns = [
            r"(?:图|图像|图片|附图)\s*[（(]?\d+[)）]?",
            r"(?:Fig\.?|Figure)\s*[（(]?\d+[)）]?",
            r"!\[[^\]]*\]\([^)]*\)",
        ]

        for pattern in formula_patterns:
            formula_matches.extend(m.group(0).strip() for m in re.finditer(pattern, raw, re.IGNORECASE))
        for pattern in image_patterns:
            image_matches.extend(m.group(0).strip() for m in re.finditer(pattern, raw, re.IGNORECASE))

        # Preserve order while deduplicating and cap payload size.
        formula_placeholders = list(dict.fromkeys([m for m in formula_matches if m]))[:4]
        image_placeholders = list(dict.fromkeys([m for m in image_matches if m]))[:4]
        return formula_placeholders, image_placeholders

    def _process_pdf(self, pdf_path: Path) -> None:
        logger.info("Processing %s", pdf_path)

        try:
            pages_text = self._extract_pages_pdfplumber(pdf_path)
        except ImportError:
            logger.warning("pdfplumber not available, using PyPDF2 fallback")
            pages_text = self._extract_pages_basic(pdf_path)

        if not pages_text:
            logger.warning("No text extracted from %s", pdf_path)
            return

        paper_id = f"paper_{pdf_path.stem.lower().replace(' ', '_')}"
        paper = Paper(
            id=paper_id,
            title=pdf_path.stem,
            authors=[],
            year=datetime.now().year,
            venue="Unknown",
            filepath=str(pdf_path),
            total_pages=len(pages_text),
            extracted_at=datetime.now(),
        )
        self.graph.add_paper(paper)

        chunk_counter = 0
        current_section = "Unknown"

        for page_idx, page_text in enumerate(pages_text, start=1):
            inferred = self._infer_section_title(page_text, fallback=current_section)
            current_section = inferred if inferred else current_section
            paragraphs = self._split_paragraphs(page_text)

            for p_idx, paragraph in enumerate(paragraphs, start=1):
                if not paragraph:
                    continue

                chunk_counter += 1
                chunk_id = f"chunk_{paper_id}_{chunk_counter:05d}"
                formula_placeholders, image_placeholders = self._extract_media_placeholders(paragraph)
                chunk = Chunk(
                    id=chunk_id,
                    paper_id=paper_id,
                    page_start=page_idx,
                    page_end=page_idx,
                    text=paragraph[:1500],
                    source=f"{paper.title} p{page_idx}",
                    chunk_index=chunk_counter,
                    section_title=current_section,
                    paragraph_index=p_idx,
                    contains_formula=bool(formula_placeholders),
                    contains_image=bool(image_placeholders),
                    formula_placeholders=formula_placeholders,
                    image_placeholders=image_placeholders,
                )
                self.graph.add_chunk(chunk)

                self.graph.add_edge(
                    Edge(
                        id=f"edge_{paper_id}_{chunk_id}",
                        source_id=paper_id,
                        target_id=chunk_id,
                        edge_type=EdgeType.CONTAINS,
                        attributes={
                            "page": page_idx,
                            "section_title": current_section,
                            "paragraph_index": p_idx,
                        },
                    )
                )

                self._attach_entity_edges(
                    paper_id=paper_id,
                    chunk_id=chunk_id,
                    text=paragraph,
                    page_idx=page_idx,
                    section_title=current_section,
                    paragraph_index=p_idx,
                )

    def _attach_entity_edges(
        self,
        paper_id: str,
        chunk_id: str,
        text: str,
        page_idx: int,
        section_title: str,
        paragraph_index: int,
    ) -> None:
        provenance = {
            "page": page_idx,
            "section_title": section_title,
            "paragraph_index": paragraph_index,
            "snippet": (text or "")[:260],
        }

        freq_hits = self.extractor.extract_frequency_bands(text)
        antenna_hits = self.extractor.extract_antenna_types(text)
        scenario_hits = self.extractor.extract_scenarios(text)
        directivity_hits = self.extractor.extract_directivities(text)
        technique_hits = self.extractor.extract_techniques(text)
        metric_hits = self.extractor.extract_metrics(text)

        for freq, conf in freq_hits:
            self._link_chunk_entity(chunk_id, freq.id, EdgeType.WORKS_AT, conf, "regex", provenance)
            self._link_paper_entity_once(paper_id, freq.id)

        for antenna, conf in antenna_hits:
            self._link_chunk_entity(chunk_id, antenna.id, EdgeType.MENTIONS, conf, "alias", provenance)
            self._link_paper_entity_once(paper_id, antenna.id)

        for scenario, conf in scenario_hits:
            self._link_chunk_entity(chunk_id, scenario.id, EdgeType.BELONGS_TO, conf, "alias", provenance)
            self._link_paper_entity_once(paper_id, scenario.id)

        for directivity, conf in directivity_hits:
            self._link_chunk_entity(chunk_id, directivity.id, EdgeType.BELONGS_TO, conf, "alias", provenance)
            self._link_paper_entity_once(paper_id, directivity.id)

        for tech, conf in technique_hits:
            self._link_chunk_entity(chunk_id, tech.id, EdgeType.USES, conf, "alias", provenance)
            self._link_paper_entity_once(paper_id, tech.id)

        for metric, conf in metric_hits:
            self._link_chunk_entity(chunk_id, metric.id, EdgeType.IMPROVES, conf, "alias", provenance)
            self._link_paper_entity_once(paper_id, metric.id)

    def _link_chunk_entity(
        self,
        chunk_id: str,
        target_id: str,
        edge_type: EdgeType,
        confidence: float,
        method: str,
        provenance: dict[str, object],
    ) -> None:
        edge_id = f"edge_{chunk_id}_{target_id}_{edge_type.value.lower()}"
        self.graph.add_edge(
            Edge(
                id=edge_id,
                source_id=chunk_id,
                target_id=target_id,
                edge_type=edge_type,
                attributes={"confidence": confidence, "extraction_method": method, **provenance},
            )
        )

    def _link_paper_entity_once(self, paper_id: str, entity_id: str) -> None:
        key = (paper_id, entity_id)
        if key in self._paper_entity_edges_seen:
            return
        self._paper_entity_edges_seen.add(key)
        edge_id = f"edge_{paper_id}_{entity_id}_from_paper"
        self.graph.add_edge(
            Edge(
                id=edge_id,
                source_id=paper_id,
                target_id=entity_id,
                edge_type=EdgeType.FROM_PAPER,
                attributes={"confidence": 0.80, "extraction_method": "aggregated_mentions"},
            )
        )

    def _extract_pages_pdfplumber(self, pdf_path: Path) -> list[str]:
        import pdfplumber

        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return pages

    def _extract_pages_basic(self, pdf_path: Path) -> list[str]:
        # Fallback chain: PyMuPDF(fitz) -> PyPDF2
        try:
            import fitz

            pages = []
            doc = fitz.open(pdf_path)
            try:
                for page in doc:
                    pages.append(page.get_text("text") or "")
            finally:
                doc.close()
            if any((t or "").strip() for t in pages):
                return pages
        except Exception:  # noqa: BLE001
            pass

        try:
            import PyPDF2

            pages = []
            with open(pdf_path, "rb") as fp:
                reader = PyPDF2.PdfReader(fp)
                for page in reader.pages:
                    pages.append(page.extract_text() or "")
            return pages
        except Exception:  # noqa: BLE001
            logger.warning("Fallback extractors unavailable; cannot extract PDF text")
            return []


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    papers_dir = Path("./RAG/Papers")
    if papers_dir.exists():
        graph = PaperGraphBuilder(papers_dir).build_from_directory()
        out = Path("./RAG/paper_graph.json")
        graph.save(out)
        logger.info("Graph saved to %s", out)
