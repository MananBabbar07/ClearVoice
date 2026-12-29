import argparse
import json
import math
import os
import sys
import time
from typing import Optional

import requests

VERDICT_LABELS = ["TRUE", "FALSE", "MISLEADING", "INSUFFICIENT EVIDENCE", "ERROR"]
EXPECTED_CLASSES = ["TRUE", "FALSE", "MISLEADING", "INSUFFICIENT EVIDENCE"]
INTERNAL_DATASETS = {"benchmark_claims.json"}


def load_claims(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def classify_dataset(path: str) -> str:
    if os.path.basename(path) in INTERNAL_DATASETS:
        return "curated (internal)"
    return "external"


def wilson_ci(correct: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    if total <= 0:
        return {"lower": 0.0, "upper": 0.0}
    p = correct / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    spread = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return {
        "lower": round(max(0.0, center - spread) * 100.0, 2),
        "upper": round(min(1.0, center + spread) * 100.0, 2),
    }


def compute_classification_metrics(
    matrix: dict[str, dict[str, int]],
    classes: Optional[list[str]] = None,
) -> dict:
    class_list = classes if classes is not None else list(matrix.keys())
    per_class: dict[str, dict] = {}
    f1_for_macro: list[float] = []

    for label in class_list:
        row = matrix.get(label, {})
        tp = row.get(label, 0)
        fp = sum(other_row.get(label, 0) for exp, other_row in matrix.items() if exp != label)
        fn = sum(val for pred, val in row.items() if pred != label)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_for_macro.append(f1)

    macro_f1 = round(sum(f1_for_macro) / len(f1_for_macro), 4) if f1_for_macro else 0.0
    return {"per_class": per_class, "macro_f1": macro_f1}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return round(ordered[int(idx)], 2)
    weight = idx - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 2)


def verify_claim(
    claim: str,
    api_url: str,
    retries: int = 3,
    retry_delay: float = 5.0,
    timeout: float = 90.0,
) -> Optional[dict]:
    url = f"{api_url.rstrip('/')}/verify"
    api_key = os.getenv("API_KEY") or os.getenv("X_API_KEY") or ""
    headers = {"X-API-Key": api_key} if api_key else {}
    for attempt in range(retries):
        try:
            response = requests.post(url, json={"claim": claim}, headers=headers, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            print(f"  Attempt {attempt + 1} failed: status {response.status_code}")
        except Exception as e:
            print(f"  Attempt {attempt + 1} error: {e}")
        if attempt < retries - 1 and retry_delay > 0:
            time.sleep(retry_delay)
    print(f"  -> ERROR after {retries} attempts")
    return None


def compute_summary(
    results: list[dict],
    baseline_accuracy: float,
    api_url: str,
    config_label: str = "default",
    claims_path: str = "benchmark_claims.json",
) -> dict:
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    errors = sum(1 for r in results if r["predicted"] == "ERROR")
    abstained = sum(1 for r in results if r["predicted"] == "INSUFFICIENT EVIDENCE")
    cached_count = sum(1 for r in results if r.get("cached"))
    uncached_count = total - cached_count
    overall_accuracy = round((correct / total) * 100, 2) if total else 0.0
    ci = wilson_ci(correct, total)
    abstention_rate = round((abstained / total) * 100, 2) if total else 0.0

    per_category: dict[str, dict] = {}
    for row in results:
        cat = row["category"]
        entry = per_category.setdefault(cat, {"total": 0, "correct": 0, "accuracy": 0.0})
        entry["total"] += 1
        if row["correct"]:
            entry["correct"] += 1
    for entry in per_category.values():
        entry["accuracy"] = round((entry["correct"] / entry["total"]) * 100, 2) if entry["total"] else 0.0

    matrix: dict[str, dict[str, int]] = {
        expected: {pred: 0 for pred in VERDICT_LABELS}
        for expected in EXPECTED_CLASSES
    }
    for row in results:
        exp = row["expected"]
        pred = row["predicted"] if row["predicted"] in VERDICT_LABELS else "ERROR"
        if exp not in matrix:
            matrix[exp] = {label: 0 for label in VERDICT_LABELS}
        matrix[exp][pred] += 1

    cls_metrics = compute_classification_metrics(matrix, list(matrix.keys()))

    latencies = [r["time_seconds"] for r in results]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return {
        "CONFIG": config_label,
        "dataset": os.path.basename(claims_path),
        "dataset_type": classify_dataset(claims_path),
        "api_url": api_url,
        "total": total,
        "correct": correct,
        "errors": errors,
        "overall_accuracy": overall_accuracy,
        "wilson_ci_95": ci,
        "baseline_accuracy": baseline_accuracy,
        "macro_f1": cls_metrics["macro_f1"],
        "per_class_metrics": cls_metrics["per_class"],
        "per_category_accuracy": per_category,
        "confusion_matrix": matrix,
        "abstention_rate": abstention_rate,
        "cache_counts": {"cached": cached_count, "uncached": uncached_count},
        "latency_seconds": {
            "avg": avg_latency,
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
    }


def print_summary(summary: dict) -> None:
    ci = summary["wilson_ci_95"]
    lat = summary["latency_seconds"]
    cache_counts = summary["cache_counts"]
    print(f"\n=== BENCHMARK SUMMARY [{summary['CONFIG']}] ===")
    print(f"Dataset          : {summary['dataset']} ({summary['dataset_type']})")
    print(f"Total claims     : {summary['total']}")
    print(f"Correct          : {summary['correct']}")
    print(f"Errors           : {summary['errors']}")
    print(
        f"Overall accuracy : {summary['overall_accuracy']}% "
        f"(95% Wilson CI: {ci['lower']}%-{ci['upper']}%, baseline: {summary['baseline_accuracy']}%)"
    )
    print(f"Macro-F1         : {summary['macro_f1']}")
    print(f"Abstention rate  : {summary['abstention_rate']}%")
    print(f"Cache counts     : cached={cache_counts['cached']} | uncached={cache_counts['uncached']}")
    print(f"Latency (s)      : avg={lat['avg']}s | p50={lat['p50']}s | p95={lat['p95']}s")

    print("\nPer-Class Metrics (precision / recall / F1 / support):")
    for label, stats in summary["per_class_metrics"].items():
        print(
            f"  {label:<22}: P={stats['precision']:.4f} "
            f"R={stats['recall']:.4f} F1={stats['f1']:.4f} (n={stats['support']})"
        )

    print("\nPer-Category Accuracy:")
    for cat, stats in sorted(summary["per_category_accuracy"].items()):
        print(f"  {cat:<14}: {stats['correct']}/{stats['total']} ({stats['accuracy']}%)")

    print("\nConfusion Matrix (rows=expected, cols=predicted):")
    header = f"  {'EXPECTED':<22} " + " ".join(f"{label[:10]:>10}" for label in VERDICT_LABELS)
    print(header)
    for exp, counts in summary["confusion_matrix"].items():
        row_str = " ".join(f"{counts[label]:>10}" for label in VERDICT_LABELS)
        print(f"  {exp:<22} {row_str}")


def run_benchmark(
    claims_path: Optional[str] = None,
    output_path: Optional[str] = None,
    api_url: Optional[str] = None,
    baseline_accuracy: Optional[float] = None,
    delay: Optional[float] = None,
    retry_delay: Optional[float] = None,
    timeout: Optional[float] = None,
    label: Optional[str] = None,
) -> dict:
    resolved_claims_path = (
        claims_path
        or os.getenv("CLAIMS_FILE")
        or os.getenv("BENCHMARK_CLAIMS_PATH", "benchmark_claims.json")
    )
    resolved_output_path = output_path or os.getenv("BENCHMARK_OUTPUT", "benchmark_results.json")
    resolved_api_url = api_url or os.getenv("API_URL", "http://localhost:8000")
    resolved_baseline = (
        float(baseline_accuracy)
        if baseline_accuracy is not None
        else float(os.getenv("BASELINE_ACCURACY", "0"))
    )
    resolved_delay = float(delay) if delay is not None else float(os.getenv("BENCHMARK_DELAY", "5"))
    resolved_retry_delay = (
        float(retry_delay)
        if retry_delay is not None
        else float(os.getenv("BENCHMARK_RETRY_DELAY", "5"))
    )
    resolved_timeout = float(timeout) if timeout is not None else float(os.getenv("BENCHMARK_TIMEOUT", "90"))
    resolved_label = label or os.getenv("BENCHMARK_LABEL", "default")

    claims = load_claims(resolved_claims_path)
    results: list[dict] = []

    for index, item in enumerate(claims):
        claim_text = item["claim"]
        expected = item["expected"]
        category = item["category"]
        print(f"[{index + 1}/{len(claims)}] Testing ({category}): {claim_text}")

        start = time.perf_counter()
        data = verify_claim(
            claim_text,
            api_url=resolved_api_url,
            retry_delay=resolved_retry_delay,
            timeout=resolved_timeout,
        )
        elapsed = round(time.perf_counter() - start, 2)

        if data is not None:
            predicted = data.get("verdict", "ERROR")
            papers = data.get("papers") or []
            top_sim = papers[0].get("similarity", 0.0) if papers and isinstance(papers[0], dict) else 0.0
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            row = {
                "id": item.get("id", index + 1),
                "claim": claim_text,
                "category": category,
                "expected": expected,
                "predicted": predicted,
                "correct": predicted == expected,
                "confidence": data.get("confidence", 0.0),
                "top_similarity": top_sim,
                "time_seconds": elapsed,
                "cached": bool(data.get("cached", False)),
                "rewritten_queries": meta.get("rewritten_queries"),
            }
            print(f"  -> {predicted} (expected {expected}, conf={row['confidence']}) in {elapsed}s")
        else:
            row = {
                "id": item.get("id", index + 1),
                "claim": claim_text,
                "category": category,
                "expected": expected,
                "predicted": "ERROR",
                "correct": False,
                "confidence": 0.0,
                "top_similarity": 0.0,
                "time_seconds": elapsed,
                "cached": False,
                "rewritten_queries": None,
            }

        results.append(row)
        if index < len(claims) - 1 and resolved_delay > 0:
            time.sleep(resolved_delay)

    summary = compute_summary(
        results,
        resolved_baseline,
        resolved_api_url,
        config_label=resolved_label,
        claims_path=resolved_claims_path,
    )
    payload = {"CONFIG": resolved_label, "summary": summary, "results": results}

    with open(resolved_output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark report to {resolved_output_path}")
    print_summary(summary)
    return payload


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default=None)
    parser.add_argument("--claims", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--baseline", type=float, default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    payload = run_benchmark(
        claims_path=args.claims,
        output_path=args.output,
        api_url=args.api_url,
        baseline_accuracy=args.baseline,
        label=args.label,
    )
    summary = payload["summary"]
    if summary["overall_accuracy"] < summary["baseline_accuracy"]:
        print(
            f"\nFAIL: accuracy {summary['overall_accuracy']}% is below baseline {summary['baseline_accuracy']}%"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
