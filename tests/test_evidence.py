from evidence import TIER_WEIGHTS, compute_evidence, tier_for, weight_for


def test_tier_for_and_weight_for_all_types():
    expected_tiers = {
        "Meta-Analysis": ("High", 1.0),
        "Systematic Review": ("High", 1.0),
        "Guideline": ("High", 1.0),
        "Randomized Controlled Trial": ("Strong", 0.7),
        "Clinical Trial": ("Strong", 0.7),
        "Observational Study": ("Moderate", 0.4),
        "Review": ("Moderate", 0.4),
        "Case Reports": ("Low", 0.15),
        "Commentary": ("Low", 0.15),
        "Other": ("Low", 0.15),
    }
    assert set(TIER_WEIGHTS.keys()) == {"High", "Strong", "Moderate", "Low"}
    for study_type, (exp_tier, exp_weight) in expected_tiers.items():
        assert tier_for(study_type) == exp_tier
        assert weight_for(study_type) == exp_weight

    assert tier_for("Unknown Custom Type") == "Low"
    assert weight_for("Unknown Custom Type") == 0.15
    assert tier_for(None) == "Low"
    assert weight_for("") == 0.15


def test_compute_evidence_weights_missing_quality_and_empty():
    empty = compute_evidence([])
    assert empty == {
        "support_weight": 0.0,
        "contradict_weight": 0.0,
        "net_score": 0.0,
        "dominant_stance": "NEUTRAL",
        "tier_counts": {"High": 0, "Strong": 0, "Moderate": 0, "Low": 0},
    }

    papers = [
        {"study_type": "Meta-Analysis", "stance": "SUPPORTS", "quality_score": 5},
        {"study_type": "Case Reports", "stance": "CONTRADICTS"},
        {"study_type": "Review", "stance": "NEUTRAL", "quality_score": 4},
    ]
    ev = compute_evidence(papers)
    assert ev["support_weight"] == 1.0
    assert ev["contradict_weight"] == 0.09
    assert ev["net_score"] == 0.91
    assert ev["dominant_stance"] == "SUPPORTS"
    assert ev["tier_counts"] == {"High": 1, "Strong": 0, "Moderate": 1, "Low": 1}

    contra = compute_evidence([{"study_type": "Guideline", "stance": "CONTRADICTS", "quality_score": 5}])
    assert contra["dominant_stance"] == "CONTRADICTS"
    assert contra["net_score"] == -1.0
