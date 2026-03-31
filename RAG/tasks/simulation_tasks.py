"""Async CST simulation task (currently with mock result backend)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from cst.result_parser import parse_result_file
from cst.script_builder import write_cst_script
from tasks.celery_app import celery_app

_SIM_ROOT = Path(os.getenv("SIM_JOB_DIR", "logs/sim_jobs"))


@celery_app.task(name="simulation.generate_and_parse", bind=True)
def generate_and_parse(self, project_name: str, params: dict) -> dict:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    workdir = _SIM_ROOT / f"{project_name}_{ts}"
    workdir.mkdir(parents=True, exist_ok=True)

    script_path = write_cst_script(project_name=project_name, params=params, output_dir=str(workdir))

    # Placeholder output until real CST batch runner is integrated.
    result_path = workdir / "result.txt"
    result_path.write_text("S11_dB=-18.2\nBandwidth_MHz=850.0\nGain_dBi=5.1\n", encoding="utf-8")

    metrics = parse_result_file(str(result_path))
    return {
        "job_id": self.request.id,
        "status": "done",
        "script_path": script_path,
        "result_path": str(result_path),
        "metrics": metrics,
    }
