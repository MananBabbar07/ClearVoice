import argparse
import json
import os
import random
import sys
from typing import Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression


def load_per_claim_records(paths: list[str]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("per_claim") or []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("predicted") == "ERROR":
                continue
            try:
                conf = float(item["confidence"])
            except (KeyError, TypeError, ValueError):
                continue
            records.append({
                "claim": item.get("claim", ""),
                "label": str(item.get("label", "UNKNOWN")),
                "predicted": str(item.get("predicted", "")),
                "confidence": max(0.0, min(1.0, conf)),
                "correct": 1 if item.get("correct") else 0,
            })
    return records


def stratified_split(records: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {}
    for rec in records:
        by_label.setdefault(rec["label"], []).append(rec)

    fit_set: list[dict] = []
    eval_set: list[dict] = []
    for label in sorted(by_label.keys()):
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        mid = len(bucket) // 2
        fit_set.extend(bucket[:mid])
        eval_set.extend(bucket[mid:])
    return fit_set, eval_set


def compute_ece(confidences: list[float], outcomes: list[int], n_bins: int = 10) -> tuple[float, list[dict]]:
    total = len(confidences)
    if total == 0:
        return 0.0, []
    ece = 0.0
    bins: list[dict] = []
    for idx in range(n_bins):
        low = idx / float(n_bins)
        high = (idx + 1) / float(n_bins)
        if idx == n_bins - 1:
            indices = [i for i, c in enumerate(confidences) if low <= c <= high]
        else:
            indices = [i for i, c in enumerate(confidences) if low <= c < high]
        count = len(indices)
        if count == 0:
            bins.append({"bin": f"{low:.1f}-{high:.1f}", "count": 0, "avg_conf": 0.0, "accuracy": 0.0})
            continue
        avg_conf = sum(confidences[i] for i in indices) / count
        acc = sum(outcomes[i] for i in indices) / count
        ece += (count / float(total)) * abs(acc - avg_conf)
        bins.append({
            "bin": f"{low:.1f}-{high:.1f}",
            "count": count,
            "avg_conf": round(avg_conf, 4),
            "accuracy": round(acc, 4),
        })
    return round(ece, 4), bins


def compute_brier(confidences: list[float], outcomes: list[int]) -> float:
    if not confidences:
        return 0.0
    return round(sum((c - y) ** 2 for c, y in zip(confidences, outcomes)) / len(confidences), 4)


def compute_coverage_accuracy(confidences: list[float], outcomes: list[int]) -> list[dict]:
    total = len(confidences)
    rows: list[dict] = []
    for step in range(10):
        threshold = round(step * 0.1, 1)
        kept = [i for i, c in enumerate(confidences) if c >= threshold]
        count = len(kept)
        coverage = round((count / float(total)) * 100.0, 2) if total else 0.0
        accuracy = round((sum(outcomes[i] for i in kept) / float(count)) * 100.0, 2) if count else 0.0
        rows.append({
            "threshold": threshold,
            "kept": count,
            "coverage": coverage,
            "accuracy": accuracy,
        })
    return rows


def fit_isotonic_knots(fit_records: list[dict]) -> dict:
    x = np.array([r["confidence"] for r in fit_records], dtype=float)
    y = np.array([r["correct"] for r in fit_records], dtype=float)
    reg = IsotonicRegression(out_of_bounds="clip")
    reg.fit(x, y)
    xp = [round(float(v), 6) for v in reg.X_thresholds_]
    fp = [round(float(v), 6) for v in reg.y_thresholds_]
    return {"xp": xp, "fp": fp}


def calibrate_records(
    records: list[dict],
    seed: int = 42,
    cal_output: str = "backend/calibration.json",
    md_output: str = "CALIBRATION.md",
) -> dict:
    fit_set, eval_set = stratified_split(records, seed=seed)
    if not fit_set or not eval_set:
        raise ValueError("Insufficient records for stratified 50/50 split")

    knots = fit_isotonic_knots(fit_set)
    eval_raw = [r["confidence"] for r in eval_set]
    eval_y = [r["correct"] for r in eval_set]
    eval_cal = [float(np.interp(c, knots["xp"], knots["fp"])) for c in eval_raw]

    ece_before, rel_before = compute_ece(eval_raw, eval_y)
    ece_after, rel_after = compute_ece(eval_cal, eval_y)
    brier_before = compute_brier(eval_raw, eval_y)
    brier_after = compute_brier(eval_cal, eval_y)
    cov_acc = compute_coverage_accuracy(eval_cal, eval_y)

    os.makedirs(os.path.dirname(os.path.abspath(cal_output)), exist_ok=True)
    with open(cal_output, "w", encoding="utf-8") as f:
        json.dump(knots, f, indent=2)

    lines = [
        "# ClearVoice Confidence Calibration Report",
        "",
        f"- Fit records: `{len(fit_set)}`",
        f"- Held-out evaluation records: `{len(eval_set)}`",
        f"- Split seed: `{seed}` (stratified 50/50 by label)",
        "",
        "## Held-Out Calibration Metrics",
        "",
        "| Metric | Raw | Calibrated (Isotonic) |",
        "|--------|-----|-----------------------|",
        f"| ECE (10 bins) | {ece_before:.4f} | {ece_after:.4f} |",
        f"| Brier Score | {brier_before:.4f} | {brier_after:.4f} |",
        "",
        "## Reliability Table (Held-Out)",
        "",
        "| Bin | Count (Raw) | Avg Conf (Raw) | Acc (Raw) | Count (Cal) | Avg Conf (Cal) | Acc (Cal) |",
        "|-----|-------------|----------------|-----------|-------------|----------------|-----------|",
    ]
    for b0, b1 in zip(rel_before, rel_after):
        lines.append(
            f"| {b0['bin']} | {b0['count']} | {b0['avg_conf']:.4f} | {b0['accuracy']:.4f} | "
            f"{b1['count']} | {b1['avg_conf']:.4f} | {b1['accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "## Coverage vs Accuracy (Calibrated Confidence)",
        "",
        "| Abstain Threshold | Kept | Coverage (%) | Accuracy (%) |",
        "|-------------------|------|--------------|--------------|",
    ])
    for row in cov_acc:
        lines.append(f"| {row['threshold']:.1f} | {row['kept']} | {row['coverage']:.2f} | {row['accuracy']:.2f} |")

    with open(md_output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "fit_count": len(fit_set),
        "eval_count": len(eval_set),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "reliability_before": rel_before,
        "reliability_after": rel_after,
        "coverage_accuracy": cov_acc,
        "knots": knots,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cal-output", default="backend/calibration.json")
    parser.add_argument("--md-output", default="CALIBRATION.md")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    records = load_per_claim_records(args.inputs)
    calibrate_records(records, seed=args.seed, cal_output=args.cal_output, md_output=args.md_output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
