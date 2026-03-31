"""CST 脚本生成器。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp_tools import cst_script_builder


def write_cst_script(project_name: str, params: dict[str, Any], output_dir: str) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = cst_script_builder(project_name=project_name, params=params)
    script_path = out_dir / f"{project_name}.vba"
    script_path.write_text(result.data.get("script", ""), encoding="utf-8")
    return str(script_path)
