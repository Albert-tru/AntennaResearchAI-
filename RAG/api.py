"""FastAPI service for the local RAG workflow."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import chromadb
from fastapi import FastAPI, HTTPException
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
from Agent.agent_tools import BM25Indexer, EmbeddingDBUtils, HybridRetriever  # noqa: E402
from Agent.rag_tools import EmbeddingClient, LLMClient, LLMConfig  # noqa: E402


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
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    max_concurrency: int = int(os.getenv("API_MAX_CONCURRENCY", "2"))


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


class BatchAskRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=200)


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
    )


cfg = AppConfig()
runtime = _build_runtime(cfg)
graph = build_workflow(runtime)
semaphore = asyncio.Semaphore(max(1, cfg.max_concurrency))

app = FastAPI(title="AntennaResearchAI RAG API", version="1.0")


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
            state = await asyncio.to_thread(graph.invoke, {"query": query})
    except Exception as exc:  # noqa: BLE001
        logger.exception("ask failed query_id=%s", query_id)
        raise HTTPException(status_code=500, detail=f"ask failed: {exc}") from exc

    elapsed_ms = (perf_counter() - t0) * 1000.0
    citations = state.get("citations", []) or []

    logger.info(
        "ask ok query_id=%s elapsed_ms=%.0f citations=%s",
        query_id,
        elapsed_ms,
        len(citations),
    )

    return {
        "query_id": query_id,
        "query": state.get("query", query),
        "answer": state.get("answer", ""),
        "citations": citations,
        "elapsed_ms": elapsed_ms,
    }


@app.post("/batch-ask")
async def batch_ask(req: BatchAskRequest) -> dict[str, object]:
    clean_queries = [q.strip() for q in req.queries if q and q.strip()]
    if not clean_queries:
        raise HTTPException(status_code=400, detail="queries must contain at least one non-empty query")

    results: list[dict[str, object]] = []
    total_start = perf_counter()

    for idx, query in enumerate(clean_queries, start=1):
        t0 = perf_counter()
        try:
            async with semaphore:
                state = await asyncio.to_thread(graph.invoke, {"query": query})
        except Exception as exc:  # noqa: BLE001
            logger.exception("batch ask failed index=%s", idx)
            results.append(
                {
                    "index": idx,
                    "query": query,
                    "error": str(exc),
                    "elapsed_ms": (perf_counter() - t0) * 1000.0,
                }
            )
            continue

        results.append(
            {
                "index": idx,
                "query": query,
                "answer": state.get("answer", ""),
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


if __name__ == "__main__":
    try:
        import uvicorn
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("uvicorn is required to run API server") from exc

    uvicorn.run(app, host=cfg.api_host, port=cfg.api_port)
