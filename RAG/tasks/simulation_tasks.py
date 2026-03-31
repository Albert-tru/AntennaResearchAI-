"""CST 仿真异步任务。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from cst.result_parser import parse_result_file
from cst.script_builder import write_cst_script
from tasks.celery_app import celery_app


@celery_app.task(name="simulation.generate_and_parse", bind=True)
def generate_and_parse(self, project_name: str, params: dict) -> dict:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    workdir = Path("RAG/logs/sim_jobs") / f"{project_name}_{ts}"
    workdir.mkdir(parents=True, exist_ok=True)

    script_path = write_cst_script(project_name=project_name, params=params, output_dir=str(workdir))

    # 占位：这里写入模拟结果文件，后续可接真实 CST batch 输出。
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
