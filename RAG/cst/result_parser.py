"""Parser wrapper for CST exported text metrics."""

from __future__ import annotations

from pathlib import Path

from mcp_tools import cst_result_parser


def parse_result_file(path: str) -> dict[str, float]:
    result_path = Path(path)
    if not result_path.exists():
        raise FileNotFoundError(f"result file not found: {result_path}")

    text = result_path.read_text(encoding="utf-8")
    result = cst_result_parser(text)
    metrics = result.data.get("metrics", {})
    return metrics if isinstance(metrics, dict) else {}
