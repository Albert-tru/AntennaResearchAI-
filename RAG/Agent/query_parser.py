"""Query entity parsing helpers for typed graph retrieval."""

from __future__ import annotations

import re
from functools import lru_cache


FREQ_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[-~到至]\s*(\d+(?:\.\d+)?)\s*(ghz|mhz)", re.IGNORECASE)
FREQ_SINGLE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ghz|mhz)", re.IGNORECASE)
FREQ_BAND_RE = re.compile(r"\b(l|s|c|x|ku|k)[- ]?band\b", re.IGNORECASE)


ANTENNA_ALIASES: dict[str, tuple[str, ...]] = {
    "antenna_vivaldi": ("vivaldi", "维瓦尔第", "拉夫双极子", "ridged waveguide"),
    "antenna_单极子": ("单极子", "monopole", "monopodal"),
    "antenna_偶极子": ("偶极子", "偶极", "dipole"),
    "antenna_螺旋": ("螺旋", "helical", "spiral"),
    "antenna_喇叭": ("喇叭", "horn", "喇叭天线"),
    "antenna_平面阵": ("平面阵", "planar array", "patch array", "阵列"),
    "antenna_裂缝": ("裂缝", "slot antenna", "slotted", "缝隙天线"),
    "antenna_微带": ("微带", "microstrip", "贴片"),
    "antenna_螺旋槽": ("螺旋槽", "helical slot"),
    "antenna_蝶形": ("蝶形天线", "bowtie", "butterfly antenna"),
}

SCENARIO_ALIASES: dict[str, tuple[str, ...]] = {
    "scenario_钻孔天线": ("钻孔", "borehole", "井中", "井下"),
    "scenario_地面天线": ("地面", "ground", "surface", "地表"),
}

DIRECTIVITY_ALIASES: dict[str, tuple[str, ...]] = {
    "directivity_全向天线": ("全向", "omnidirectional", "omni"),
    "directivity_定向天线": ("定向", "directional", "beam"),
}

TECHNIQUE_ALIASES: dict[str, tuple[str, ...]] = {
    "tech_fss": ("fss", "frequency selective surface", "频率选择表面"),
    "tech_超材料": ("metamaterial", "超材料"),
    "tech_铁氧体加载": ("ferrite", "铁氧体", "ferrite loading"),
    "tech_背腔反射": ("back cavity", "背腔", "cavity backing", "反射腔"),
    "tech_阻抗匹配": ("impedance matching", "阻抗匹配", "matching network"),
}

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "metric_增益": ("gain", "增益"),
    "metric_方向性": ("directivity", "方向性"),
    "metric_带宽": ("bandwidth", "带宽"),
    "metric_s11": ("s11", "回波损耗", "return loss"),
}


def _to_freq_id(label: str) -> str:
    return f"freq_{label.lower().replace(' ', '_').replace('-', '_').replace('.', '')}"


@lru_cache(maxsize=1)
def _load_spacy_model():
    try:
        import spacy
    except Exception:  # noqa: BLE001
        return None

    for model_name in ("zh_core_web_sm", "en_core_web_sm"):
        try:
            return spacy.load(model_name)
        except Exception:  # noqa: BLE001
            continue
    return None


def _extract_candidates_with_ner(query: str) -> list[str]:
    nlp = _load_spacy_model()
    if nlp is None:
        return []
    try:
        doc = nlp(query)
    except Exception:  # noqa: BLE001
        return []
    return [ent.text.strip().lower() for ent in doc.ents if ent.text.strip()]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def _extract_by_alias(query: str, aliases_map: dict[str, tuple[str, ...]]) -> list[str]:
    text = (query or "").strip().lower()
    if not text:
        return []
    candidates = [text] + _extract_candidates_with_ner(text)

    found: list[str] = []
    for entity_id, aliases in aliases_map.items():
        for alias in aliases:
            a = alias.lower()
            if any(a in c for c in candidates):
                found.append(entity_id)
                break
    return _dedupe(found)


def extract_frequencies_from_query(query: str) -> list[str]:
    text = (query or "").strip()
    if not text:
        return []

    matches: list[str] = []

    for m in FREQ_RANGE_RE.finditer(text):
        lo, hi, unit = m.groups()
        matches.append(_to_freq_id(f"{lo}-{hi}{unit.upper()}"))

    for m in FREQ_SINGLE_RE.finditer(text):
        val, unit = m.groups()
        matches.append(_to_freq_id(f"{val}{unit.upper()}"))

    for m in FREQ_BAND_RE.finditer(text):
        band = m.group(1).upper()
        matches.append(_to_freq_id(f"{band}-Band"))

    for cand in _extract_candidates_with_ner(text):
        m = FREQ_SINGLE_RE.search(cand)
        if m:
            val, unit = m.groups()
            matches.append(_to_freq_id(f"{val}{unit.upper()}"))

    return _dedupe(matches)


def extract_antennas_from_query(query: str) -> list[str]:
    text = (query or "").strip().lower()
    found = _extract_by_alias(text, ANTENNA_ALIASES)

    cn_generic = re.findall(r"([\u4e00-\u9fff]{1,8})天线", text)
    found.extend([f"antenna_{item.strip()}" for item in cn_generic if item.strip()])
    return _dedupe(found)


def extract_scenarios_from_query(query: str) -> list[str]:
    return _extract_by_alias(query, SCENARIO_ALIASES)


def extract_directivities_from_query(query: str) -> list[str]:
    return _extract_by_alias(query, DIRECTIVITY_ALIASES)


def extract_techniques_from_query(query: str) -> list[str]:
    return _extract_by_alias(query, TECHNIQUE_ALIASES)


def extract_metrics_from_query(query: str) -> list[str]:
    return _extract_by_alias(query, METRIC_ALIASES)
