import json
import os
import shutil
import tempfile

from scripts import agreement, calibrate


def test_compute_ece_on_toy_example():
    confs = [0.1, 0.15, 0.85, 0.9]
    outcomes = [0, 0, 1, 1]
    ece, bins = compute_ece_result = calibrate.compute_ece(confs, outcomes, n_bins=10)
    assert len(bins) == 10
    assert compute_ece_result[0] == 0.125
    assert ece == 0.125


def test_stratified_split_is_deterministic_and_balanced():
    records = [
        {"claim": f"t{i}", "label": "TRUE", "predicted": "TRUE", "confidence": 0.8, "correct": 1}
        for i in range(10)
    ] + [
        {"claim": f"f{i}", "label": "FALSE", "predicted": "FALSE", "confidence": 0.7, "correct": 1}
        for i in range(6)
    ]
    fit1, eval1 = calibrate.stratified_split(records, seed=42)
    fit2, eval2 = calibrate.stratified_split(records, seed=42)
    assert [r["claim"] for r in fit1] == [r["claim"] for r in fit2]
    assert [r["claim"] for r in eval1] == [r["claim"] for r in eval2]
    assert sum(1 for r in fit1 if r["label"] == "TRUE") == 5
    assert sum(1 for r in eval1 if r["label"] == "TRUE") == 5
    assert sum(1 for r in fit1 if r["label"] == "FALSE") == 3
    assert sum(1 for r in eval1 if r["label"] == "FALSE") == 3


def test_calibrate_records_writes_outputs():
    records = [
        {
            "claim": f"c{i}",
            "label": "TRUE" if i % 2 == 0 else "FALSE",
            "predicted": "TRUE",
            "confidence": i / 20.0,
            "correct": 1 if i >= 10 else 0,
        }
        for i in range(20)
    ]
    work_dir = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
    try:
        cal_path = os.path.join(work_dir, "calibration.json")
        md_path = os.path.join(work_dir, "CALIBRATION.md")
        result = calibrate.calibrate_records(records, seed=42, cal_output=cal_path, md_output=md_path)
        assert os.path.exists(cal_path)
        assert os.path.exists(md_path)
        with open(cal_path, encoding="utf-8") as f:
            knots = json.load(f)
        assert len(knots["xp"]) == len(knots["fp"])
        assert len(knots["xp"]) >= 1
        assert len(result["coverage_accuracy"]) == 10
        assert "ECE (10 bins)" in open(md_path, encoding="utf-8").read()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_agreement_computation_and_markdown():
    records = [
        {"predicted": "TRUE", "judge_derived_verdict": "TRUE", "label": "TRUE"},
        {"predicted": "TRUE", "judge_derived_verdict": "FALSE", "label": "FALSE"},
        {"predicted": "FALSE", "judge_derived_verdict": "TRUE", "label": "FALSE"},
        {"predicted": "MISLEADING", "judge_derived_verdict": "TRUE", "label": "FALSE"},
    ]
    stats = agreement.compute_agreement(records)
    assert stats["total"] == 4
    assert stats["agree"] == 1
    assert stats["disagree"] == 3
    assert stats["agreement_rate"] == 25.0
    assert stats["disagreements"]["verdict_matched_label"] == 1
    assert stats["disagreements"]["judge_matched_label"] == 1
    assert stats["disagreements"]["neither_matched_label"] == 1
    md = agreement.render_agreement_markdown(stats)
    assert "25.00%" in md
    assert "Judge matched label" in md
