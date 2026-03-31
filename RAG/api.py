"""FastAPI service for the local RAG workflow."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import threading

import chromadb
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def _load_env_file(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _load_local_env() -> None:
    for env_path in (Path(".env"), Path("./RAG/.env")):
        if env_path.exists():
            _load_env_file(env_path)


_load_local_env()

from Agent.workflow import Runtime, build_workflow  # noqa: E402
from Agent.agent_tools import BM25Indexer, EmbeddingDBUtils, GraphRetriever, HybridRetriever  # noqa: E402
from Agent.rag_tools import EmbeddingClient, LLMClient, LLMConfig  # noqa: E402
from Agent.paper_graph_models import PaperGraph  # noqa: E402
from Agent.query_parser import (
    extract_antennas_from_query,
    extract_directivities_from_query,
    extract_frequencies_from_query,
    extract_metrics_from_query,
    extract_scenarios_from_query,
    extract_techniques_from_query,
)  # noqa: E402


@dataclass
class AppConfig:
    papers_dir: str = os.getenv("PAPERS_DIR", "./RAG/Papers")
    chroma_path: str = os.getenv("CHROMA_PATH", "./RAG/Chroma_db")
    embedding_model_path: str | None = os.getenv("EMBEDDING_MODEL_PATH")
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://192.168.16.1:11434")
    vllm_model: str = os.getenv("VLLM_MODEL", "qwen3-vl:8b")
    max_tokens: int = int(os.getenv("VLLM_MAX_TOKENS", "500"))
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_SEC", "60"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "4000"))
    per_chunk_chars: int = int(os.getenv("PER_CHUNK_CHARS", "300"))
    top_k: int = int(os.getenv("TOP_K", "6"))
    graph_top_k: int = int(os.getenv("GRAPH_TOP_K", os.getenv("TOP_K", "6")))
    graph_hops: int = int(os.getenv("GRAPH_HOPS", "1"))
    paper_graph_path: str = os.getenv("PAPER_GRAPH_PATH", "./RAG/paper_graph.json")
    graph_full_node_limit: int = int(os.getenv("GRAPH_FULL_NODE_LIMIT", "1600"))
    graph_full_edge_limit: int = int(os.getenv("GRAPH_FULL_EDGE_LIMIT", "5000"))
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    max_concurrency: int = int(os.getenv("API_MAX_CONCURRENCY", "2"))
    frontend_origin: str = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


class BatchAskRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=200)


class SimulationSubmitRequest(BaseModel):
    project_name: str = Field(min_length=1, max_length=128)
    params: dict = Field(default_factory=dict)


def _build_runtime(cfg: AppConfig) -> Runtime:
    if not cfg.embedding_model_path:
        raise RuntimeError("EMBEDDING_MODEL_PATH is required for API startup")

    llm_config = LLMConfig(
        base_url=cfg.vllm_base_url,
        model=cfg.vllm_model,
        max_tokens=cfg.max_tokens,
        ollama_timeout_sec=cfg.ollama_timeout_sec,
    )
    llm_client = LLMClient(llm_config)
    embedding_client = EmbeddingClient(cfg.embedding_model_path)

    db = EmbeddingDBUtils(
        persist_dir=str(Path(cfg.chroma_path)),
        collection_name="papers",
        embedding_client=embedding_client,
    )

    bm25 = BM25Indexer()
    retriever = HybridRetriever(db=db, bm25=bm25, reranker=None)
    retriever.refresh_bm25()

    return Runtime(
        retriever=retriever,
        llm_client=llm_client,
        max_context_chars=cfg.max_context_chars,
        per_chunk_chars=cfg.per_chunk_chars,
        top_k=cfg.top_k,
        graph_top_k=cfg.graph_top_k,
        graph_hops=cfg.graph_hops,
    )


cfg = AppConfig()
_runtime: Runtime | None = None
_graph = None
_graph_retriever: GraphRetriever | None = None
semaphore = asyncio.Semaphore(max(1, cfg.max_concurrency))
_offline_graph_cache: PaperGraph | None = None
_offline_graph_mtime: float | None = None
_init_lock = threading.Lock()

app = FastAPI(title="AntennaResearchAI RAG API", version="1.1")


def _ensure_runtime_initialized() -> None:
    """Initialize runtime/graph exactly once, safe for concurrent requests."""
    global _runtime, _graph, _graph_retriever

    if _runtime is not None and _graph is not None and _graph_retriever is not None:
        return

    with _init_lock:
        if _runtime is not None and _graph is not None and _graph_retriever is not None:
            return

        logger.info("Initializing runtime and graph...")
        runtime = _build_runtime(cfg)
        graph = build_workflow(runtime)
        graph_retriever = GraphRetriever(base_retriever=runtime.retriever, hops=cfg.graph_hops)

        _runtime = runtime
        _graph = graph
        _graph_retriever = graph_retriever
        logger.info("Runtime, graph, and graph_retriever initialized successfully")


@app.on_event("startup")
async def startup_event() -> None:
    """Start runtime initialization in background to keep API responsive during model warmup."""
    logger.info("API startup: Starting background initialization...")
    asyncio.create_task(asyncio.to_thread(_ensure_runtime_initialized))
    logger.info("API startup: Server ready (background initialization in progress)")


def _get_runtime() -> Runtime:
    """Get runtime, lazily initializing if needed."""
    _ensure_runtime_initialized()
    if _runtime is None:
        raise RuntimeError("Runtime initialization failed.")
    return _runtime


def _get_graph():
    """Get workflow graph, lazily initializing if needed."""
    _ensure_runtime_initialized()
    if _graph is None:
        raise RuntimeError("Graph initialization failed.")
    return _graph


def _get_graph_retriever() -> GraphRetriever:
    """Get graph retriever, lazily initializing if needed."""
    _ensure_runtime_initialized()
    if _graph_retriever is None:
        raise RuntimeError("Graph retriever initialization failed.")
    return _graph_retriever


app.add_middleware(
    CORSMiddleware,
    allow_origins=[cfg.frontend_origin, "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_offline_graph() -> PaperGraph | None:
    global _offline_graph_cache, _offline_graph_mtime
    configured = Path(cfg.paper_graph_path)
    candidates = [
        configured,
        (Path(__file__).resolve().parent / configured).resolve() if not configured.is_absolute() else configured,
        (Path(__file__).resolve().parent / "paper_graph.json").resolve(),
        Path("./RAG/paper_graph.json").resolve(),
        Path("./paper_graph.json").resolve(),
    ]
    graph_path = next((p for p in candidates if p.exists()), None)
    if graph_path is None:
        return None

    mtime = graph_path.stat().st_mtime
    if _offline_graph_cache is not None and _offline_graph_mtime == mtime:
        return _offline_graph_cache

    _offline_graph_cache = PaperGraph.load(graph_path)
    _offline_graph_mtime = mtime
    return _offline_graph_cache


def _resolve_graph_node(graph_obj: PaperGraph, node_id: str) -> dict[str, object] | None:
    if node_id in graph_obj.chunks:
        c = graph_obj.chunks[node_id]
        return {
            "id": c.id,
            "label": c.id,
            "type": "Chunk",
            "paper_id": c.paper_id,
            "source": c.source,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "section_title": c.section_title,
            "paragraph_index": c.paragraph_index,
            "text": c.text,
            "contains_formula": c.contains_formula,
            "contains_image": c.contains_image,
            "formula_placeholders": c.formula_placeholders,
            "image_placeholders": c.image_placeholders,
        }

    if node_id in graph_obj.papers:
        p = graph_obj.papers[node_id]
        return {
            "id": p.id,
            "label": p.title,
            "type": "Paper",
            "title": p.title,
            "authors": p.authors,
            "year": p.year,
            "venue": p.venue,
            "filepath": p.filepath,
        }

    if node_id in graph_obj.freq_bands:
        f = graph_obj.freq_bands[node_id]
        return {
            "id": f.id,
            "label": f.name,
            "type": "FrequencyBand",
            "name": f.name,
            "min_mhz": f.min_mhz,
            "max_mhz": f.max_mhz,
            "aliases": f.aliases,
        }

    if node_id in graph_obj.antenna_types:
        a = graph_obj.antenna_types[node_id]
        return {
            "id": a.id,
            "label": a.name,
            "type": "AntennaType",
            "name": a.name,
            "aliases": a.aliases,
        }

    if node_id in graph_obj.scenarios:
        s = graph_obj.scenarios[node_id]
        return {
            "id": s.id,
            "label": s.name,
            "type": "Scenario",
            "name": s.name,
            "aliases": s.aliases,
        }

    if node_id in graph_obj.directivities:
        d = graph_obj.directivities[node_id]
        return {
            "id": d.id,
            "label": d.name,
            "type": "Directivity",
            "name": d.name,
            "aliases": d.aliases,
        }

    if node_id in graph_obj.techniques:
        t = graph_obj.techniques[node_id]
        return {
            "id": t.id,
            "label": t.name,
            "type": "Technique",
            "name": t.name,
            "aliases": t.aliases,
        }

    if node_id in graph_obj.metrics:
        m = graph_obj.metrics[node_id]
        return {
            "id": m.id,
            "label": m.name,
            "type": "PerformanceMetric",
            "name": m.name,
            "aliases": m.aliases,
            "unit": m.unit,
        }

    # Compatibility for graph-fusion synthetic nodes from /graph:
    # - src::<paper_source>
    # - ent::<entity_text>
    if node_id.startswith("src::"):
        src_name = node_id[len("src::") :].strip()
        src_name_lower = src_name.lower()
        for paper in graph_obj.papers.values():
            title = str(getattr(paper, "title", "") or "")
            filepath = str(getattr(paper, "filepath", "") or "")
            if title == src_name or filepath.endswith(src_name):
                return {
                    "id": paper.id,
                    "label": title or src_name,
                    "type": "Paper",
                    "title": title,
                    "authors": paper.authors,
                    "year": paper.year,
                    "venue": paper.venue,
                    "filepath": filepath,
                }
            if src_name_lower and (
                src_name_lower in title.lower() or src_name_lower in filepath.lower() or title.lower() in src_name_lower
            ):
                return {
                    "id": paper.id,
                    "label": title or src_name,
                    "type": "Paper",
                    "title": title,
                    "authors": paper.authors,
                    "year": paper.year,
                    "venue": paper.venue,
                    "filepath": filepath,
                }

        return {
            "id": node_id,
            "label": src_name or node_id,
            "type": "Paper",
            "title": src_name or node_id,
            "source_only": True,
        }

    if node_id.startswith("ent::"):
        ent_text = node_id[len("ent::") :].strip()
        ent_lower = ent_text.lower()

        def _match_name_or_alias(name: str, aliases: list[str] | tuple[str, ...]) -> bool:
            if name.lower() == ent_lower:
                return True
            return any(str(a).lower() == ent_lower for a in aliases or [])

        for col in (
            graph_obj.freq_bands,
            graph_obj.antenna_types,
            graph_obj.scenarios,
            graph_obj.directivities,
            graph_obj.techniques,
            graph_obj.metrics,
        ):
            for item in col.values():
                name = str(getattr(item, "name", "") or "")
                aliases = getattr(item, "aliases", []) or []
                if _match_name_or_alias(name, aliases):
                    return _resolve_graph_node(graph_obj, item.id)

        return {
            "id": node_id,
            "label": ent_text or node_id,
            "type": "Entity",
            "name": ent_text or node_id,
            "synthetic": True,
        }

    return None


def _collect_evidence_chunks(graph_obj: PaperGraph, node_id: str, top_k: int) -> list[dict[str, object]]:
    scored: dict[str, dict[str, object]] = {}

    def _upsert_chunk(chunk_id: str, confidence: float, edge_type: str, extraction_method: str) -> None:
        if chunk_id not in graph_obj.chunks:
            return
        chunk = graph_obj.chunks[chunk_id]
        payload = {
            "chunk_id": chunk.id,
            "paper_id": chunk.paper_id,
            "source": chunk.source,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "section_title": chunk.section_title,
            "paragraph_index": chunk.paragraph_index,
            "text": chunk.text,
            "contains_formula": chunk.contains_formula,
            "contains_image": chunk.contains_image,
            "formula_placeholders": chunk.formula_placeholders,
            "image_placeholders": chunk.image_placeholders,
            "confidence": confidence,
            "edge_type": edge_type,
            "extraction_method": extraction_method,
        }
        existed = scored.get(chunk.id)
        if existed is None or confidence > float(existed.get("confidence", 0.0) or 0.0):
            scored[chunk.id] = payload

    for edge in graph_obj.edges.values():
        if edge.target_id != node_id:
            continue
        if edge.source_id not in graph_obj.chunks:
            continue
        conf = float(edge.attributes.get("confidence", edge.weight or 0.0) or 0.0)
        _upsert_chunk(
            edge.source_id,
            conf,
            edge.edge_type.value,
            str(edge.attributes.get("extraction_method", "incoming_chunk_link")),
        )

    if node_id in graph_obj.papers:
        for edge in graph_obj.edges.values():
            if edge.source_id != node_id or edge.target_id not in graph_obj.chunks:
                continue
            conf = float(edge.attributes.get("confidence", 0.9) or 0.9)
            _upsert_chunk(edge.target_id, conf, edge.edge_type.value, "paper_contains")

    paper_ids: set[str] = set()
    for edge_id in graph_obj.reverse_adjacency.get(node_id, []):
        e = graph_obj.edges.get(edge_id)
        if e is None:
            continue
        if e.edge_type.value == "FROM_PAPER" and e.source_id in graph_obj.papers:
            paper_ids.add(e.source_id)

    for paper_id in paper_ids:
        for edge_id in graph_obj.adjacency.get(paper_id, []):
            e = graph_obj.edges.get(edge_id)
            if e is None or e.target_id not in graph_obj.chunks:
                continue
            conf = float(e.attributes.get("confidence", 0.55) or 0.55)
            _upsert_chunk(e.target_id, conf, e.edge_type.value, "entity_via_paper")

    ranked = sorted(scored.values(), key=lambda x: float(x.get("confidence", 0.0) or 0.0), reverse=True)
    return ranked[:top_k]



@app.get("/health")
def health() -> dict[str, object]:
    info: dict[str, object] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "papers_dir": cfg.papers_dir,
        "papers_count": len(list(Path(cfg.papers_dir).glob("*.pdf"))),
        "chroma_path": cfg.chroma_path,
        "llm_base_url": cfg.vllm_base_url,
        "llm_model": cfg.vllm_model,
        "api_max_concurrency": cfg.max_concurrency,
        "graph_hops": cfg.graph_hops,
    }
    try:
        client = chromadb.PersistentClient(path=cfg.chroma_path)
        collection = client.get_or_create_collection(name="papers")
        info["chroma_ok"] = True
        info["chroma_count"] = collection.count()
    except Exception as exc:  # noqa: BLE001
        info["chroma_ok"] = False
        info["chroma_error"] = str(exc)
    return info


@app.post("/ask")
async def ask(req: AskRequest) -> dict[str, object]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query must not be empty")

    query_id = uuid4().hex[:12]
    t0 = perf_counter()

    try:
        async with semaphore:
            state = await asyncio.to_thread(_get_graph().invoke, {"query": query})
    except Exception as exc:  # noqa: BLE001
        logger.exception("ask failed query_id=%s", query_id)
        raise HTTPException(status_code=500, detail=f"ask failed: {exc}") from exc

    elapsed_ms = (perf_counter() - t0) * 1000.0
    citations = state.get("citations", []) or []

    return {
        "query_id": query_id,
        "query": state.get("query", query),
        "answer": state.get("answer", ""),
        "route": state.get("route", "rag"),
        "route_confidence": float(state.get("route_confidence", 0.0) or 0.0),
        "route_reason": state.get("route_reason", ""),
        "route_keywords": state.get("route_keywords", []) or [],
        "retrieval_trace": state.get("retrieval_trace", []) or [],
        "citations": citations,
        "elapsed_ms": elapsed_ms,
    }


@app.get("/ask")
async def ask_via_get(query: str = Query(..., min_length=1, max_length=2000)) -> dict[str, object]:
    """Convenience endpoint for browser/direct URL testing."""
    return await ask(AskRequest(query=query))

@app.get("/ask-stream")
async def ask_stream(query: str = Query(..., min_length=1, max_length=2000)) -> StreamingResponse:
    clean_query = query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="query must not be empty")

    async with semaphore:
        state = await asyncio.to_thread(_get_graph().invoke, {"query": clean_query})

    answer = state.get("answer", "")
    meta = {
        "route": state.get("route", "rag"),
        "route_confidence": float(state.get("route_confidence", 0.0) or 0.0),
        "citations": state.get("citations", []) or [],
    }

    async def event_gen():
        yield f"event: meta\ndata: {json.dumps(meta, ensure_ascii=False)}\n\n"
        for token in answer.split():
            yield f"event: token\ndata: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.03)
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/batch-ask")
async def batch_ask(req: BatchAskRequest) -> dict[str, object]:
    clean_queries = [q.strip() for q in req.queries if q and q.strip()]
    if not clean_queries:
        raise HTTPException(status_code=400, detail="queries must contain at least one non-empty query")

    results: list[dict[str, object]] = []
    total_start = perf_counter()

    for idx, q in enumerate(clean_queries, start=1):
        t0 = perf_counter()
        try:
            async with semaphore:
                state = await asyncio.to_thread(_get_graph().invoke, {"query": q})
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "index": idx,
                    "query": q,
                    "error": str(exc),
                    "elapsed_ms": (perf_counter() - t0) * 1000.0,
                }
            )
            continue

        results.append(
            {
                "index": idx,
                "query": q,
                "answer": state.get("answer", ""),
                "route": state.get("route", "rag"),
                "route_confidence": float(state.get("route_confidence", 0.0) or 0.0),
                "route_reason": state.get("route_reason", ""),
                "citations": state.get("citations", []) or [],
                "elapsed_ms": (perf_counter() - t0) * 1000.0,
            }
        )

    total_ms = (perf_counter() - total_start) * 1000.0
    return {
        "count": len(results),
        "total_ms": total_ms,
        "avg_ms": (total_ms / len(results)) if results else 0.0,
        "results": results,
    }


@app.post("/simulate/submit")
def simulate_submit(req: SimulationSubmitRequest) -> dict[str, object]:
    try:
        from tasks.simulation_tasks import generate_and_parse

        task = generate_and_parse.delay(req.project_name, req.params)
        return {"task_id": task.id, "status": "queued"}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"submit failed: {exc}") from exc


@app.get("/simulate/{task_id}")
def simulate_status(task_id: str) -> dict[str, object]:
    try:
        from celery.result import AsyncResult
        from tasks.celery_app import celery_app

        result = AsyncResult(task_id, app=celery_app)
        payload: dict[str, object] = {"task_id": task_id, "state": result.state}
        if result.state == "SUCCESS":
            payload["result"] = result.result
        elif result.state in {"FAILURE", "REVOKED"}:
            payload["error"] = str(result.result)
        return payload
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"status failed: {exc}") from exc


@app.get("/graph")
def graph_view(
    query: str = Query("", max_length=2000),
    focus_type: str = Query("", description="Optional focus type: antenna|frequency|scenario|directivity|technique|performance|entity"),
    max_nodes: int = Query(0, ge=0, le=8000, description="Node cap for offline full-graph mode; 0 uses server default"),
    max_edges: int = Query(0, ge=0, le=30000, description="Edge cap for offline full-graph mode; 0 uses server default"),
) -> dict[str, object]:
    clean_query = query.strip()
    t0 = perf_counter()

    freq_entities = set(extract_frequencies_from_query(clean_query)) if clean_query else set()
    antenna_entities = set(extract_antennas_from_query(clean_query)) if clean_query else set()
    scenario_entities = set(extract_scenarios_from_query(clean_query)) if clean_query else set()
    directivity_entities = set(extract_directivities_from_query(clean_query)) if clean_query else set()
    technique_entities = set(extract_techniques_from_query(clean_query)) if clean_query else set()
    metric_entities = set(extract_metrics_from_query(clean_query)) if clean_query else set()
    focus_norm = focus_type.strip().lower()

    def _entity_type(entity_text: str) -> str:
        candidate = str(entity_text).strip().lower()
        if candidate in antenna_entities:
            return "AntennaType"
        if candidate in freq_entities:
            return "FrequencyBand"
        if candidate in scenario_entities:
            return "Scenario"
        if candidate in directivity_entities:
            return "Directivity"
        if candidate in technique_entities:
            return "Technique"
        if candidate in metric_entities:
            return "PerformanceMetric"
        if "antenna" in candidate or "天线" in candidate:
            return "AntennaType"
        if "ghz" in candidate or "mhz" in candidate or "band" in candidate:
            return "FrequencyBand"
        if any(x in candidate for x in ("钻孔", "borehole", "地面", "ground", "surface")):
            return "Scenario"
        if any(x in candidate for x in ("全向", "定向", "omni", "directional", "beam")):
            return "Directivity"
        if any(x in candidate for x in ("fss", "metamaterial", "超材料", "阻抗匹配", "铁氧体")):
            return "Technique"
        if any(x in candidate for x in ("增益", "gain", "带宽", "bandwidth", "s11", "return loss")):
            return "PerformanceMetric"
        return "Entity"

    def _is_highlighted(node_type: str, node_id: str) -> bool:
        nid = node_id.lower()
        if focus_norm == "antenna":
            return node_type == "AntennaType" or any(a in nid for a in antenna_entities)
        if focus_norm == "frequency":
            return node_type == "FrequencyBand" or any(f in nid for f in freq_entities)
        if focus_norm == "scenario":
            return node_type == "Scenario" or any(s in nid for s in scenario_entities)
        if focus_norm == "directivity":
            return node_type == "Directivity" or any(d in nid for d in directivity_entities)
        if focus_norm == "technique":
            return node_type == "Technique" or any(t in nid for t in technique_entities)
        if focus_norm == "performance":
            return node_type == "PerformanceMetric" or any(m in nid for m in metric_entities)
        if focus_norm == "entity":
            return node_type in {"AntennaType", "FrequencyBand", "Scenario", "Directivity", "Technique", "PerformanceMetric", "Entity"}
        return (
            any(a in nid for a in antenna_entities)
            or any(f in nid for f in freq_entities)
            or any(s in nid for s in scenario_entities)
            or any(d in nid for d in directivity_entities)
            or any(t in nid for t in technique_entities)
            or any(m in nid for m in metric_entities)
        )

    nodes: list[dict[str, object]] = []
    links: list[dict[str, object]] = []
    seen: set[str] = set()

    if not clean_query:
        graph_obj = _load_offline_graph()
        if graph_obj is None:
            return {
                "query": "",
                "nodes": [],
                "links": [],
                "route": "offline-full",
                "hits": 0,
                "focus_type": focus_norm or "auto",
                "highlighted_count": 0,
                "offline_graph_available": False,
                "query_entities": {
                    "frequencies": [],
                    "antennas": [],
                    "scenarios": [],
                    "directivities": [],
                    "techniques": [],
                    "metrics": [],
                },
                "elapsed_ms": (perf_counter() - t0) * 1000.0,
            }

        node_limit = max_nodes or cfg.graph_full_node_limit
        edge_limit = max_edges or cfg.graph_full_edge_limit

        def _append_node(node: dict[str, object]) -> bool:
            node_id = str(node.get("id", ""))
            if not node_id or node_id in seen or len(nodes) >= node_limit:
                return False
            nodes.append(node)
            seen.add(node_id)
            return True

        for paper in graph_obj.papers.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": paper.id,
                    "group": 1,
                    "label": paper.title,
                    "type": "Paper",
                    "highlighted": _is_highlighted("Paper", paper.id),
                }
            )

        for ent in graph_obj.freq_bands.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": ent.id,
                    "group": 3,
                    "label": ent.name,
                    "type": "FrequencyBand",
                    "highlighted": _is_highlighted("FrequencyBand", ent.id),
                }
            )

        for ent in graph_obj.antenna_types.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": ent.id,
                    "group": 3,
                    "label": ent.name,
                    "type": "AntennaType",
                    "highlighted": _is_highlighted("AntennaType", ent.id),
                }
            )

        for ent in graph_obj.scenarios.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": ent.id,
                    "group": 3,
                    "label": ent.name,
                    "type": "Scenario",
                    "highlighted": _is_highlighted("Scenario", ent.id),
                }
            )

        for ent in graph_obj.directivities.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": ent.id,
                    "group": 3,
                    "label": ent.name,
                    "type": "Directivity",
                    "highlighted": _is_highlighted("Directivity", ent.id),
                }
            )

        for ent in graph_obj.techniques.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": ent.id,
                    "group": 3,
                    "label": ent.name,
                    "type": "Technique",
                    "highlighted": _is_highlighted("Technique", ent.id),
                }
            )

        for ent in graph_obj.metrics.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": ent.id,
                    "group": 3,
                    "label": ent.name,
                    "type": "PerformanceMetric",
                    "highlighted": _is_highlighted("PerformanceMetric", ent.id),
                }
            )

        for chunk in graph_obj.chunks.values():
            if len(nodes) >= node_limit:
                break
            _append_node(
                {
                    "id": chunk.id,
                    "group": 2,
                    "label": chunk.id,
                    "type": "Chunk",
                    "section_title": chunk.section_title,
                    "paragraph_index": chunk.paragraph_index,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "highlighted": _is_highlighted("Chunk", chunk.id),
                }
            )

        for edge in graph_obj.edges.values():
            if len(links) >= edge_limit:
                break
            if edge.source_id in seen and edge.target_id in seen:
                links.append(
                    {
                        "source": edge.source_id,
                        "target": edge.target_id,
                        "type": edge.edge_type.value,
                    }
                )

        elapsed_ms = (perf_counter() - t0) * 1000.0
        highlighted_count = sum(1 for n in nodes if n.get("highlighted"))

        return {
            "query": "",
            "nodes": nodes,
            "links": links,
            "route": "offline-full",
            "hits": len(nodes),
            "focus_type": focus_norm or "auto",
            "highlighted_count": highlighted_count,
            "offline_graph_available": True,
            "offline_totals": {
                "papers": len(graph_obj.papers),
                "chunks": len(graph_obj.chunks),
                "edges": len(graph_obj.edges),
                "frequencies": len(graph_obj.freq_bands),
                "antennas": len(graph_obj.antenna_types),
                "scenarios": len(graph_obj.scenarios),
                "directivities": len(graph_obj.directivities),
                "techniques": len(graph_obj.techniques),
                "metrics": len(graph_obj.metrics),
            },
            "sampling": {
                "node_limit": node_limit,
                "edge_limit": edge_limit,
                "returned_nodes": len(nodes),
                "returned_links": len(links),
            },
            "query_entities": {
                "frequencies": [],
                "antennas": [],
                "scenarios": [],
                "directivities": [],
                "techniques": [],
                "metrics": [],
            },
            "elapsed_ms": elapsed_ms,
        }

    hits = _get_graph_retriever().retrieve(clean_query, top_k=max(4, cfg.graph_top_k))

    for hit in hits[:14]:
        cid = str(hit.get("chunk_id", hit.get("id", "chunk")))
        src = str(hit.get("source", "unknown"))

        chunk_node = {
            "id": cid,
            "group": 2,
            "label": cid,
            "type": "Chunk",
            "score": float(hit.get("score", 0.0) or 0.0),
            "highlighted": _is_highlighted("Chunk", cid),
            "section_title": hit.get("section_title", "Unknown"),
            "paragraph_index": hit.get("paragraph_index", 0),
        }
        if cid not in seen:
            nodes.append(chunk_node)
            seen.add(cid)

        src_id = f"src::{src}"
        if src_id not in seen:
            nodes.append(
                {
                    "id": src_id,
                    "group": 1,
                    "label": src,
                    "type": "Paper",
                    "highlighted": _is_highlighted("Paper", src_id),
                }
            )
            seen.add(src_id)

        links.append({"source": src_id, "target": cid, "type": "CONTAINS"})

        for ent in (hit.get("matched_entities") or [])[:8]:
            ent_text = str(ent)
            ent_id = f"ent::{ent_text}"
            ent_type = _entity_type(ent_text)
            if ent_id not in seen:
                nodes.append(
                    {
                        "id": ent_id,
                        "group": 3,
                        "label": ent_text,
                        "type": ent_type,
                        "highlighted": _is_highlighted(ent_type, ent_id),
                    }
                )
                seen.add(ent_id)
            links.append({"source": cid, "target": ent_id, "type": "MENTIONS"})

    elapsed_ms = (perf_counter() - t0) * 1000.0
    highlighted_count = sum(1 for n in nodes if n.get("highlighted"))

    return {
        "query": clean_query,
        "nodes": nodes,
        "links": links,
        "route": "graph-fusion",
        "hits": len(hits),
        "focus_type": focus_norm or "auto",
        "highlighted_count": highlighted_count,
        "query_entities": {
            "frequencies": sorted(freq_entities),
            "antennas": sorted(antenna_entities),
            "scenarios": sorted(scenario_entities),
            "directivities": sorted(directivity_entities),
            "techniques": sorted(technique_entities),
            "metrics": sorted(metric_entities),
        },
        "elapsed_ms": elapsed_ms,
    }


@app.get("/graph/node/{node_id:path}")
def graph_node_detail(node_id: str, top_k_chunks: int = Query(8, ge=1, le=30)) -> dict[str, object]:
    graph_obj = _load_offline_graph()
    if graph_obj is None:
        raise HTTPException(status_code=404, detail="offline graph not available")

    node = _resolve_graph_node(graph_obj, node_id)
    if node is None:
        raise HTTPException(status_code=404, detail=f"node not found: {node_id}")

    node_type = str(node.get("type", "Entity"))

    neighbor_edges = list(dict.fromkeys(graph_obj.adjacency.get(node_id, []) + graph_obj.reverse_adjacency.get(node_id, [])))
    neighbors: list[dict[str, object]] = []
    for edge_id in neighbor_edges:
        edge = graph_obj.edges.get(edge_id)
        if edge is None:
            continue
        neighbor_id = edge.target_id if edge.source_id == node_id else edge.source_id
        neighbor = _resolve_graph_node(graph_obj, neighbor_id)
        if neighbor is None:
            continue
        neighbors.append(
            {
                "id": neighbor.get("id", neighbor_id),
                "label": neighbor.get("label", neighbor_id),
                "type": neighbor.get("type", "Entity"),
                "edge_type": edge.edge_type.value,
                "confidence": float(edge.attributes.get("confidence", edge.weight or 0.0) or 0.0),
            }
        )

    if node_type == "Chunk":
        evidence_chunks = [
            {
                "chunk_id": node.get("id", node_id),
                "paper_id": node.get("paper_id", ""),
                "source": node.get("source", ""),
                "page_start": node.get("page_start", 0),
                "page_end": node.get("page_end", 0),
                "section_title": node.get("section_title", "Unknown"),
                "paragraph_index": node.get("paragraph_index", 0),
                "text": node.get("text", ""),
                "contains_formula": bool(node.get("contains_formula", False)),
                "contains_image": bool(node.get("contains_image", False)),
                "formula_placeholders": list(node.get("formula_placeholders", [])),
                "image_placeholders": list(node.get("image_placeholders", [])),
                "confidence": 1.0,
                "edge_type": "SELF",
                "extraction_method": "direct_chunk",
            }
        ]
    else:
        evidence_chunks = _collect_evidence_chunks(graph_obj, node_id, top_k=top_k_chunks)

    return {
        "node": node,
        "neighbors": neighbors,
        "evidence_chunks": evidence_chunks,
        "neighbor_count": len(neighbors),
    }

if __name__ == "__main__":
    try:
        import uvicorn
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("uvicorn is required to run API server") from exc

    uvicorn.run(app, host=cfg.api_host, port=cfg.api_port)
