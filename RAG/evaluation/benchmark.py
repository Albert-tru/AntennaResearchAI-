"""简化评测脚本：读取问答集并输出指标汇总。"""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.metrics import evaluate_pair


def run_eval(dataset_path: str, pred_path: str) -> dict:
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    preds = json.loads(Path(pred_path).read_text(encoding="utf-8"))

    by_q = {x["query"]: x for x in preds}
    ems: list[float] = []
    ovs: list[float] = []

    for row in dataset:
        q = row.get("query", "")
        gold = row.get("answer", "")
        pred = by_q.get(q, {}).get("answer", "")
        s = evaluate_pair(pred=pred, gold=gold)
        ems.append(s.exact_match)
        ovs.append(s.token_overlap)

    report = {
        "count": len(dataset),
        "exact_match": (sum(ems) / len(ems)) if ems else 0.0,
        "token_overlap": (sum(ovs) / len(ovs)) if ovs else 0.0,
    }
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG 评测")
    parser.add_argument("--dataset", required=True, help="标注数据，JSON 列表")
    parser.add_argument("--pred", required=True, help="预测结果，JSON 列表")
    args = parser.parse_args()

    out = run_eval(args.dataset, args.pred)
    print(json.dumps(out, ensure_ascii=False, indent=2))
