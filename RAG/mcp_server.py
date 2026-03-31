"""天线领域 MCP Server（stdio）。"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp_tools import (
    antenna_calc,
    cst_result_parser,
    cst_script_builder,
    depth_estimator,
    param_validator,
    unit_convert,
)

mcp = FastMCP("antenna-tools-mcp")


@mcp.tool()
def tool_antenna_calc(freq_ghz: float, velocity_factor: float = 0.7) -> dict[str, Any]:
    return antenna_calc(freq_ghz=freq_ghz, velocity_factor=velocity_factor).__dict__


@mcp.tool()
def tool_param_validator(params: dict[str, Any]) -> dict[str, Any]:
    return param_validator(params).__dict__


@mcp.tool()
def tool_depth_estimator(freq_mhz: float, epsilon_r: float = 9.0) -> dict[str, Any]:
    return depth_estimator(freq_mhz=freq_mhz, epsilon_r=epsilon_r).__dict__


@mcp.tool()
def tool_unit_convert(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    return unit_convert(value=value, from_unit=from_unit, to_unit=to_unit).__dict__


@mcp.tool()
def tool_cst_script_builder(project_name: str, params: dict[str, Any]) -> dict[str, Any]:
    return cst_script_builder(project_name=project_name, params=params).__dict__


@mcp.tool()
def tool_cst_result_parser(content: str) -> dict[str, Any]:
    return cst_result_parser(content).__dict__


if __name__ == "__main__":
    mcp.run(transport="stdio")
