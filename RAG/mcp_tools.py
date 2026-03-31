"""天线领域工具函数集合，可被 LangGraph Tool 节点与 MCP 复用。"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt
from typing import Any


@dataclass
class ToolResult:
    tool: str
    status: str
    summary: str
    data: dict[str, Any]


def unit_convert(value: float, from_unit: str, to_unit: str) -> ToolResult:
    unit_map = {
        "hz": 1.0,
        "khz": 1e3,
        "mhz": 1e6,
        "ghz": 1e9,
        "m": 1.0,
        "cm": 1e-2,
        "mm": 1e-3,
    }
    f = from_unit.strip().lower()
    t = to_unit.strip().lower()
    if f not in unit_map or t not in unit_map:
        return ToolResult("unit_convert", "error", "不支持的单位", {"value": value, "from": from_unit, "to": to_unit})
    converted = value * unit_map[f] / unit_map[t]
    return ToolResult("unit_convert", "ok", "单位换算完成", {"value": converted, "from": from_unit, "to": to_unit})


def depth_estimator(freq_mhz: float, epsilon_r: float = 9.0) -> ToolResult:
    if freq_mhz <= 0 or epsilon_r <= 1:
        return ToolResult("depth_estimator", "error", "参数非法：频率和介电常数需大于阈值", {})
    # 经验近似：穿透深度与频率成反比，与介电常数开方成反比
    depth_m = 30.0 / (freq_mhz * sqrt(epsilon_r))
    return ToolResult("depth_estimator", "ok", "穿透深度估算完成", {"depth_m": round(depth_m, 4)})


def antenna_calc(freq_ghz: float, velocity_factor: float = 0.7) -> ToolResult:
    if freq_ghz <= 0 or not (0.1 <= velocity_factor <= 1.0):
        return ToolResult("antenna_calc", "error", "参数非法：频率需>0，速度因子需在0.1到1.0", {})
    c = 3e8
    wavelength = c / (freq_ghz * 1e9)
    dipole_len = 0.5 * wavelength * velocity_factor
    return ToolResult(
        "antenna_calc",
        "ok",
        "半波振子长度估算完成",
        {"wavelength_m": round(wavelength, 6), "dipole_length_m": round(dipole_len, 6)},
    )


def param_validator(params: dict[str, Any]) -> ToolResult:
    required = ["freq_ghz", "bandwidth_mhz", "target_depth_m"]
    missing = [k for k in required if k not in params]
    if missing:
        return ToolResult("param_validator", "error", f"缺少参数: {missing}", {"missing": missing})

    errs: list[str] = []
    freq = float(params["freq_ghz"])
    bw = float(params["bandwidth_mhz"])
    depth = float(params["target_depth_m"])
    if not (0.05 <= freq <= 6.0):
        errs.append("freq_ghz 超出范围(0.05~6.0)")
    if not (1 <= bw <= 5000):
        errs.append("bandwidth_mhz 超出范围(1~5000)")
    if not (0.1 <= depth <= 200):
        errs.append("target_depth_m 超出范围(0.1~200)")

    if errs:
        return ToolResult("param_validator", "error", "; ".join(errs), {"errors": errs})
    return ToolResult("param_validator", "ok", "参数校验通过", {"normalized": params})


def cst_script_builder(project_name: str, params: dict[str, Any]) -> ToolResult:
    lines = [
        "' CST VBA Script (auto-generated)",
        f"' Project: {project_name}",
        "Sub Main()",
        "  With Units",
        "    .Geometry \"mm\"",
        "    .Frequency \"GHz\"",
        "  End With",
    ]
    for k, v in params.items():
        lines.append(f"  ' {k} = {v}")
    lines.extend([
        "  ' TODO: add geometry and solver commands",
        "End Sub",
    ])
    script = "\n".join(lines)
    return ToolResult("cst_script_builder", "ok", "CST 脚本已生成", {"script": script})


def cst_result_parser(content: str) -> ToolResult:
    # 支持简单 key=value 文本解析
    metrics: dict[str, float] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or "=" not in line:
            continue
        k, v = [x.strip() for x in line.split("=", 1)]
        try:
            metrics[k] = float(v)
        except ValueError:
            continue
    return ToolResult("cst_result_parser", "ok", "CST 结果解析完成", {"metrics": metrics})
