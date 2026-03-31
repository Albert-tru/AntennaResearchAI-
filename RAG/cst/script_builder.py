"""Helpers to generate CST VBA scripts from structured params."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mcp_tools import cst_script_builder

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_project_name(project_name: str) -> str:
    name = _SAFE_NAME_RE.sub("_", (project_name or "").strip())
    return name or "simulation"


def write_cst_script(project_name: str, params: dict[str, Any], output_dir: str) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_name = _safe_project_name(project_name)
    result = cst_script_builder(project_name=safe_name, params=params)
    script = str(result.data.get("script", "")).strip()
    if not script:
        raise ValueError("empty CST script generated")

    script_path = out_dir / f"{safe_name}.vba"
    script_path.write_text(script + "\n", encoding="utf-8")
    return str(script_path)
