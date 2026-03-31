"""Data ingestion and hybrid retrieval tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
import fitz
from rank_bm25 import BM25Okapi

from mcp_tools import antenna_calc, depth_estimator, param_validator, unit_convert

from .graph_rag import LocalGraphRAG
from .rag_tools import EmbeddingClient, Reranker


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def chunk_text(text: str, chunk_size: int = 700, chunk_overlap: int = 120) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(text):
        end = min(start + chunk_size, len(text))
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start += step
    return chunks


def extract_text_from_pdf(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    pages: list[str] = []
    for p in doc:
        pages.append(p.get_text("text"))
    doc.close()
    return "\n".join(pages)


@dataclass
class EmbeddingDBUtils:
    persist_dir: str
    collection_name: str
    embedding_client: EmbeddingClient

    def __post_init__(self) -> None:
        client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = client.get_or_create_collection(name=self.collection_name)

    def count(self) -> int:
        return int(self.collection.count())

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        if not chunks:
            return 0
        ids = [str(x["id"]) for x in chunks]
        docs = [str(x["text"]) for x in chunks]
        metas = [dict(x["metadata"]) for x in chunks]
        embs = self.embedding_client.embed_documents(docs)
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        return len(chunks)

    def similarity_search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        qvec = self.embedding_client.embed_query(query)
        result = self.collection.query(
            query_embeddings=[qvec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        hits: list[dict[str, Any]] = []
        for i in range(len(docs)):
            dist = float(dists[i]) if i < len(dists) else 0.0
            hits.append(
                {
                    "id": str((metas[i] or {}).get("chunk_id", f"vec_{i}")),
                    "text": str(docs[i]),
                    "source": str((metas[i] or {}).get("source", "unknown")),
                    "chunk_id": str((metas[i] or {}).get("chunk_id", f"vec_{i}")),
                    "score": 1.0 / (1.0 + dist),
                    "channel": "vector",
                }
            )
        return hits

    def all_documents(self) -> list[dict[str, Any]]:
        result = self.collection.get(include=["documents", "metadatas"])
        ids = result.get("ids", [])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])
        records: list[dict[str, Any]] = []
        for i in range(len(ids)):
            meta = metas[i] if i < len(metas) and metas[i] else {}
            records.append(
                {
                    "id": str(ids[i]),
                    "text": str(docs[i]),
                    "source": str(meta.get("source", "unknown")),
                    "chunk_id": str(meta.get("chunk_id", ids[i])),
                }
            )
        return records


class BM25Indexer:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    def build(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        corpus = [tokenize(x.get("text", "")) for x in records]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        if self._bm25 is None or not self.records:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        hits: list[dict[str, Any]] = []
        for i in order:
            r = self.records[i]
            hits.append(
                {
                    "id": str(r["id"]),
                    "text": str(r["text"]),
                    "source": str(r.get("source", "unknown")),
                    "chunk_id": str(r.get("chunk_id", r["id"])),
                    "score": float(scores[i]),
                    "channel": "bm25",
                }
            )
        return hits


class HybridRetriever:
    def __init__(
        self,
        db: EmbeddingDBUtils,
        bm25: BM25Indexer,
        reranker: Reranker | None = None,
    ) -> None:
        self.db = db
        self.bm25 = bm25
        self.reranker = reranker

    def refresh_bm25(self) -> int:
        records = self.db.all_documents()
        self.bm25.build(records)
        return len(records)

    def retrieve(
        self,
        query: str,
        top_k_vec: int = 8,
        top_k_bm25: int = 8,
        top_k_final: int = 8,
    ) -> list[dict[str, Any]]:
        vec_hits = self.db.similarity_search(query, top_k=top_k_vec)
        bm_hits = self.bm25.search(query, top_k=top_k_bm25)

        chapter_match = re.search(r"第\s*([一二三四五六七八九十百0-9]+)\s*章", query)
        source_hint_match = re.search(r"([\u4e00-\u9fff]{2,8})的论文", query)
        source_hint = source_hint_match.group(1) if source_hint_match else ""

        merged: dict[str, dict[str, Any]] = {}
        for rank, item in enumerate(vec_hits, start=1):
            rid = item["id"]
            merged.setdefault(rid, item.copy())
            merged[rid]["rrf"] = merged[rid].get("rrf", 0.0) + 1.0 / (60.0 + rank)
        for rank, item in enumerate(bm_hits, start=1):
            rid = item["id"]
            merged.setdefault(rid, item.copy())
            merged[rid]["rrf"] = merged[rid].get("rrf", 0.0) + 1.0 / (60.0 + rank)

        candidates = sorted(merged.values(), key=lambda x: float(x.get("rrf", 0.0)), reverse=True)
        candidates = candidates[: max(top_k_final * 3, top_k_final)]

        for item in candidates:
            bonus = 0.0
            text = str(item.get("text", ""))
            source = str(item.get("source", ""))
            if chapter_match:
                chapter_tag = chapter_match.group(1)
                if f"第{chapter_tag}章" in text or f"第 {chapter_tag} 章" in text:
                    bonus += 0.45
                if "本章" in text or "章节" in text or "chapter" in text.lower():
                    bonus += 0.12
            if source_hint and source_hint in source:
                bonus += 0.25
            item["retrieval_bonus"] = bonus

        if self.reranker:
            docs = [str(x.get("text", "")) for x in candidates]
            rerank_scores = self.reranker.score(query, docs)
            for i, s in enumerate(rerank_scores):
                candidates[i]["rerank_score"] = float(s)
            candidates.sort(
                key=lambda x: (
                    float(x.get("rerank_score", 0.0)) + float(x.get("retrieval_bonus", 0.0)),
                    float(x.get("rrf", 0.0)),
                ),
                reverse=True,
            )
        else:
            candidates.sort(
                key=lambda x: float(x.get("rrf", 0.0)) + float(x.get("retrieval_bonus", 0.0)),
                reverse=True,
            )

        final_hits = candidates[:top_k_final]
        for i, x in enumerate(final_hits, start=1):
            x["rank"] = i
            x["score"] = float(x.get("rerank_score", x.get("rrf", 0.0))) + float(x.get("retrieval_bonus", 0.0))
        return final_hits


@dataclass
class GraphRetriever:
    """GraphRAG retriever that re-ranks hybrid hits using local graph expansion."""

    base_retriever: HybridRetriever
    hops: int = 1

    def __post_init__(self) -> None:
        self.graph_rag = LocalGraphRAG()

    def retrieve(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        base_hits = self.base_retriever.retrieve(query, top_k_final=max(top_k, 12))
        return self.graph_rag.retrieve(query=query, base_hits=base_hits, top_k=top_k, hops=self.hops)


class ToolRunner:
    """Tool execution shim for antenna domain requests."""

    def run(self, query: str) -> dict[str, Any]:
        text = (query or "").lower()
        if "单位" in text or "convert" in text:
            r = unit_convert(value=1.0, from_unit="ghz", to_unit="mhz")
            return r.__dict__
        if "深度" in text or "depth" in text:
            r = depth_estimator(freq_mhz=500.0, epsilon_r=9.0)
            return r.__dict__
        if "参数" in text or "校验" in text or "validate" in text:
            r = param_validator({"freq_ghz": 1.0, "bandwidth_mhz": 600, "target_depth_m": 6.0})
            return r.__dict__
        r = antenna_calc(freq_ghz=1.0, velocity_factor=0.7)
        return r.__dict__


def build_index_from_papers(
    papers_dir: str,
    db: EmbeddingDBUtils,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    manifest_path: str | None = None,
) -> dict[str, Any]:
    paper_root = Path(papers_dir)
    pdf_files = sorted(paper_root.rglob("*.pdf"))
    total_chunks = 0
    per_file: list[dict[str, Any]] = []

    for pdf in pdf_files:
        raw_text = extract_text_from_pdf(pdf)
        chunks = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        payload: list[dict[str, Any]] = []
        for idx, ch in enumerate(chunks):
            chunk_id = f"{pdf.stem}_{idx:04d}"
            payload.append(
                {
                    "id": chunk_id,
                    "text": ch,
                    "metadata": {
                        "source": str(pdf.name),
                        "chunk_id": chunk_id,
                    },
                }
            )
        inserted = db.upsert_chunks(payload)
        total_chunks += inserted
        per_file.append({"file": str(pdf.name), "chunks": inserted})

    report = {
        "indexed_files": len(pdf_files),
        "indexed_chunks": total_chunks,
        "collection_count": db.count(),
        "details": per_file,
        "updated_at": datetime.utcnow().isoformat() + "Z",
    }
    if manifest_path:
        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
