"""RAG 基础评测指标。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScoreReport:
    exact_match: float
    token_overlap: float


def _tokenize(text: str) -> set[str]:
    return set((text or "").lower().replace("，", " ").replace("。", " ").split())


def evaluate_pair(pred: str, gold: str) -> ScoreReport:
    p = (pred or "").strip()
    g = (gold or "").strip()
    em = 1.0 if p == g and g else 0.0
    pt = _tokenize(p)
    gt = _tokenize(g)
    overlap = (len(pt & gt) / len(gt)) if gt else 0.0
    return ScoreReport(exact_match=em, token_overlap=overlap)
