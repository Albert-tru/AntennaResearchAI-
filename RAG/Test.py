"""Minimal async-like smoke test scaffold for future Ragas integration."""

from __future__ import annotations

import json
from pathlib import Path


def run_smoke() -> None:
    manifest = Path("RAG/Data/index_manifest.json")
    if not manifest.exists():
        print("[WARN] manifest not found. Run build-db first.")
        return
    data = json.loads(manifest.read_text(encoding="utf-8"))
    print("[OK] indexed_files:", data.get("indexed_files", 0))
    print("[OK] indexed_chunks:", data.get("indexed_chunks", 0))


if __name__ == "__main__":
    run_smoke()
