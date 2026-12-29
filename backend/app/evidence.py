from typing import Optional

TIER_WEIGHTS: dict[str, dict] = {
    "High": {
        "weight": 1.0,
        "types": ["Meta-Analysis", "Systematic Review", "Guideline"],
    },
    "Strong": {
        "weight": 0.7,
        "types": ["Randomized Controlled Trial", "Clinical Trial"],
    },
    "Moderate": {
        "weight": 0.4,
        "types": ["Observational Study", "Review"],
    },
    "Low": {
        "weight": 0.15,
        "types": ["Case Reports", "Commentary", "Other"],
    },
}

_TYPE_TO_TIER: dict[str, str] = {}
for _tier_name, _meta in TIER_WEIGHTS.items():
    for _study_type in _meta["types"]:
        _TYPE_TO_TIER[_study_type.lower()] = _tier_name


def tier_for(study_type: Optional[str]) -> str:
    if not study_type:
        return "Low"
    return _TYPE_TO_TIER.get(str(study_type).strip().lower(), "Low")


def weight_for(study_type: Optional[str]) -> float:
    return float(TIER_WEIGHTS[tier_for(study_type)]["weight"])


def _safe_quality_score(value) -> float:
    if value is None:
        return 3.0
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 3.0
    return score


def compute_evidence(judge_papers: list) -> dict:
    support_weight = 0.0
    contradict_weight = 0.0
    tier_counts = {"High": 0, "Strong": 0, "Moderate": 0, "Low": 0}

    for paper in judge_papers or []:
        if not isinstance(paper, dict):
            continue
        study_type = paper.get("study_type", "Other")
        tier = tier_for(study_type)
        tier_counts[tier] += 1
        weight = weight_for(study_type)
        quality = _safe_quality_score(paper.get("quality_score"))
        signed_magnitude = weight * (quality / 5.0)
        stance = str(paper.get("stance", "NEUTRAL")).upper()
        if stance == "SUPPORTS":
            support_weight += signed_magnitude
        elif stance == "CONTRADICTS":
            contradict_weight += signed_magnitude

    support_weight = round(support_weight, 4)
    contradict_weight = round(contradict_weight, 4)
    net_score = round(support_weight - contradict_weight, 4)

    if support_weight > contradict_weight:
        dominant_stance = "SUPPORTS"
    elif contradict_weight > support_weight:
        dominant_stance = "CONTRADICTS"
    else:
        dominant_stance = "NEUTRAL"

    return {
        "support_weight": support_weight,
        "contradict_weight": contradict_weight,
        "net_score": net_score,
        "dominant_stance": dominant_stance,
        "tier_counts": tier_counts,
    }
