"""RAG CLI for question answering over local PDFs."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path


def _load_env_file(path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing env vars."""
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
    """Load .env from workspace root and from ./RAG/.env when present."""
    for env_path in (Path(".env"), Path("./RAG/.env")):
        if env_path.exists():
            _load_env_file(env_path)


# Ensure env is loaded early so downstream modules that read os.getenv at import time see it.
_load_local_env()


from Agent.workflow import Runtime, build_workflow  # noqa: E402
from Agent.agent_tools import (  # noqa: E402
    BM25Indexer,
    EmbeddingDBUtils,
    HybridRetriever,
    build_index_from_papers,
)
from Agent.rag_tools import EmbeddingClient, LLMClient, LLMConfig  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def build_runtime(args: argparse.Namespace) -> Runtime:
    llm_config = LLMConfig(
        base_url=args.vllm_base_url,
        model=args.vllm_model,
        max_tokens=args.max_tokens,
        ollama_timeout_sec=args.ollama_timeout_sec,
    )
    llm_client = LLMClient(llm_config)

    embedding_client = EmbeddingClient(args.embedding_model_path)

    db = EmbeddingDBUtils(
        persist_dir=str(Path(args.chroma_path)),
        collection_name="papers",
        embedding_client=embedding_client,
    )

    bm25 = BM25Indexer()
    retriever = HybridRetriever(db=db, bm25=bm25, reranker=None)
    retriever.refresh_bm25()

    return Runtime(
        retriever=retriever,
        llm_client=llm_client,
        max_context_chars=args.max_context_chars,
        per_chunk_chars=args.per_chunk_chars,
        top_k=args.top_k,
        graph_top_k=args.graph_top_k,
        graph_hops=args.graph_hops,
    )


def cmd_build_db(args: argparse.Namespace) -> None:
    logging.info(f"Building Chroma DB from papers in {args.papers_dir}...")
    embedding_client = EmbeddingClient(args.embedding_model_path)

    db = EmbeddingDBUtils(
        persist_dir=str(Path(args.chroma_path)),
        collection_name="papers",
        embedding_client=embedding_client,
    )

    build_index_from_papers(
        papers_dir=str(args.papers_dir),
        db=db,
        # 可选：chunk_size=700, chunk_overlap=120, manifest_path=None
    )
    logging.info("✓ Chroma DB built successfully")

def cmd_health_check(args: argparse.Namespace) -> None:
    import chromadb

    health: dict[str, object] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "papers_dir": str(args.papers_dir),
        "papers_count": len(list(Path(args.papers_dir).glob("*.pdf"))),
        "chroma_path": str(args.chroma_path),
        "llm_base_url": args.vllm_base_url,
        "llm_model": args.vllm_model,
    }

    try:
        client = chromadb.PersistentClient(path=args.chroma_path)
        collection = client.get_or_create_collection(name="papers")
        health["chroma_count"] = collection.count()
        health["chroma_ok"] = True
    except Exception as e:
        health["chroma_ok"] = False
        health["chroma_error"] = str(e)

    print(json.dumps(health, indent=2, ensure_ascii=False))


def cmd_ask(args: argparse.Namespace) -> None:
    runtime = build_runtime(args)
    app = build_workflow(runtime)

    start_time = datetime.now()
    state = app.invoke({"query": args.query})
    elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000

    print("\n# RAG Answer\n")
    print(f"Question: {state.get('query', args.query)}\n")
    print("## Answer\n")
    print(state.get("answer", ""))

    citations = state.get("citations", []) or []
    route = state.get("route", "rag")
    route_conf = float(state.get("route_confidence", 0.0) or 0.0)
    route_reason = state.get("route_reason", "")
    if citations:
        print("\n## Citations")
        for i, citation in enumerate(citations, 1):
            print(f"- [{i}] {citation}")

    print("\n## Route")
    print(f"- path: {route}")
    print(f"- confidence: {route_conf:.2f}")
    if route_reason:
        print(f"- reason: {route_reason}")

    trace = state.get("retrieval_trace", []) or []
    if trace:
        print("\n## Trace")
        for step in trace:
            print(f"- {step}")

    logging.info(f"ask done in {elapsed_ms:.0f} ms, route={route}, citations={len(citations)}")


def cmd_batch_ask(args: argparse.Namespace) -> None:
    queries_file = Path(args.queries_file)
    if not queries_file.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_file}")

    if queries_file.suffix.lower() == ".json":
        data = json.loads(queries_file.read_text(encoding="utf-8"))
        queries = data if isinstance(data, list) else data.get("queries", [])
    else:
        query_text = queries_file.read_text(encoding="utf-8").strip()
        queries = [line.strip() for line in query_text.splitlines() if line.strip()]

    logging.info(f"Loaded {len(queries)} queries from {queries_file}")

    runtime = build_runtime(args)
    app = build_workflow(runtime)

    results: list[dict[str, object]] = []
    for i, query in enumerate(queries, 1):
        logging.info(f"Processing query {i}/{len(queries)}: {query[:80]}...")
        start_time = datetime.now()
        state = app.invoke({"query": query})
        elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000

        results.append(
            {
                "index": i,
                "query": query,
                "answer": state.get("answer", ""),
                "route": state.get("route", "rag"),
                "route_confidence": float(state.get("route_confidence", 0.0) or 0.0),
                "citations": state.get("citations", []) or [],
                "elapsed_ms": elapsed_ms,
            }
        )

    output_file = Path(args.output or f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    output_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info(f"✓ Results saved to {output_file}")

    total_time = sum(float(r["elapsed_ms"]) for r in results) if results else 0.0
    avg_time = total_time / len(results) if results else 0.0
    print("\n## Batch Processing Summary")
    print(f"- Total queries: {len(results)}")
    print(f"- Total time: {total_time/1000:.1f}s")
    print(f"- Avg per query: {avg_time:.0f}ms")
    print(f"- Output file: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG system for document QA")

    parser.add_argument("--papers-dir", default=os.getenv("PAPERS_DIR", "./RAG/Papers"), help="Directory with PDF papers")
    parser.add_argument("--chroma-path", default=os.getenv("CHROMA_PATH", "./RAG/Chroma_db"), help="Path to Chroma DB")
    parser.add_argument("--embedding-model-path", default=os.getenv("EMBEDDING_MODEL_PATH"), help="Path to embedding model")

    parser.add_argument("--vllm-base-url", default=os.getenv("VLLM_BASE_URL", "http://192.168.16.1:11434"), help="LLM base URL")
    parser.add_argument("--vllm-model", default=os.getenv("VLLM_MODEL", "qwen3-vl:8b"), help="LLM model name")
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("VLLM_MAX_TOKENS", "500")), help="Max tokens for LLM")
    parser.add_argument("--ollama-timeout-sec", type=int, default=int(os.getenv("OLLAMA_TIMEOUT_SEC", "60")), help="Ollama timeout in seconds")

    parser.add_argument("--max-context-chars", type=int, default=int(os.getenv("MAX_CONTEXT_CHARS", "4000")), help="Max context length in chars")
    parser.add_argument("--per-chunk-chars", type=int, default=int(os.getenv("PER_CHUNK_CHARS", "300")), help="Per-chunk display length")
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "6")), help="Top-k retrieval results")
    parser.add_argument("--graph-top-k", type=int, default=int(os.getenv("GRAPH_TOP_K", os.getenv("TOP_K", "6"))), help="Top-k graph retrieval results")
    parser.add_argument("--graph-hops", type=int, default=int(os.getenv("GRAPH_HOPS", "1")), help="Graph expansion hops")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    subparsers.add_parser("build-db", help="Build Chroma vector DB from papers")
    subparsers.add_parser("health-check", help="Check system health")

    ask_parser = subparsers.add_parser("ask", help="Answer a single question")
    ask_parser.add_argument("--query", required=True, help="Question to answer")

    batch_parser = subparsers.add_parser("batch-ask", help="Answer multiple questions from file")
    batch_parser.add_argument("--queries-file", required=True, help="File with queries (JSON or text)")
    batch_parser.add_argument("--output", help="Output JSON file (default: auto-generated)")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        raise SystemExit(1)

    needs_embedding = args.command in {"build-db", "ask", "batch-ask"}
    if needs_embedding and not args.embedding_model_path:
        parser.error("--embedding-model-path is required (or set EMBEDDING_MODEL_PATH in RAG/.env)")

    handlers = {
        "build-db": cmd_build_db,
        "health-check": cmd_health_check,
        "ask": cmd_ask,
        "batch-ask": cmd_batch_ask,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        raise SystemExit(1)

    handler(args)


if __name__ == "__main__":
    main()
