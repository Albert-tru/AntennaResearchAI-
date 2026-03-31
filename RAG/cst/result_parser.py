"""CST 结果解析器。"""

from __future__ import annotations

from pathlib import Path

from mcp_tools import cst_result_parser


def parse_result_file(path: str) -> dict[str, float]:
    text = Path(path).read_text(encoding="utf-8")
    result = cst_result_parser(text)
    return result.data.get("metrics", {})
