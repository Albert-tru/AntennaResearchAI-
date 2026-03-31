"""CST 仿真任务数据结构。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimulationInput:
    project_name: str
    freq_ghz: float
    bandwidth_mhz: float
    target_depth_m: float
    epsilon_r: float = 9.0


@dataclass
class SimulationOutput:
    job_id: str
    status: str
    script_path: str
    result_path: str
