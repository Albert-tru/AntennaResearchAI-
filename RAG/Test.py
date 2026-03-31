"""Smoke checks for retrieval pipeline bootstrap and router behavior."""

from __future__ import annotations

import json
from pathlib import Path

from Agent.graph_rag import LocalGraphRAG
from Agent.router import QueryRouter


def run_manifest_smoke() -> None:
    manifest = Path("RAG/Data/index_manifest.json")
    if not manifest.exists():
        print("[WARN] manifest not found. Run build-db first.")
        return
    data = json.loads(manifest.read_text(encoding="utf-8"))
    print("[OK] indexed_files:", data.get("indexed_files", 0))
    print("[OK] indexed_chunks:", data.get("indexed_chunks", 0))


def run_router_smoke() -> None:
    router = QueryRouter()
    samples = [
        "请计算1GHz天线参数并估算穿透深度",
        "这些论文之间的关系图谱是什么",
        "蝶形天线在1GHz有什么参数特点",
    ]
    for q in samples:
        decision = router.route_query(q)
        print(f"[ROUTER] route={decision.route} conf={decision.confidence:.2f} reason={decision.reason} q={q}")


def run_graph_smoke() -> None:
    graph = LocalGraphRAG()
    query = "钻孔雷达天线 参数 关系"
    base_hits = [
        {
            "id": "a",
            "chunk_id": "a",
            "source": "paper1.pdf",
            "text": "钻孔雷达天线参数包括增益和带宽，结构关系与馈电方式密切相关。",
            "score": 0.3,
        },
        {
            "id": "b",
            "chunk_id": "b",
            "source": "paper2.pdf",
            "text": "探地雷达在复杂介质中的传播深度依赖频率与介电常数。",
            "score": 0.2,
        },
    ]
    hits = graph.retrieve(query=query, base_hits=base_hits, top_k=2, hops=1)
    print("[GRAPH] hits:", len(hits))
    if hits:
        print("[GRAPH] top matched entities:", hits[0].get("matched_entities", []))


def run_smoke() -> None:
    run_manifest_smoke()
    run_router_smoke()
    run_graph_smoke()


if __name__ == "__main__":
    run_smoke()
