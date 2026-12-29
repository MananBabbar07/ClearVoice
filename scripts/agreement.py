import argparse
import json
import sys
from typing import Optional


def load_records(paths: list[str]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("per_claim") or []:
            if isinstance(item, dict):
                records.append(item)
    return records


def compute_agreement(records: list[dict]) -> dict:
    total = 0
    agree = 0
    disagree = 0
    verdict_right = 0
    judge_right = 0
    neither_right = 0

    for item in records:
        predicted = item.get("predicted")
        judge_verdict = item.get("judge_derived_verdict")
        label = item.get("label")
        if predicted is None or judge_verdict is None:
            continue
        total += 1
        if predicted == judge_verdict:
            agree += 1
        else:
            disagree += 1
            if predicted == label:
                verdict_right += 1
            elif judge_verdict == label:
                judge_right += 1
            else:
                neither_right += 1

    agreement_rate = round((agree / float(total)) * 100.0, 2) if total else 0.0
    verdict_win_rate = round((verdict_right / float(disagree)) * 100.0, 2) if disagree else 0.0
    judge_win_rate = round((judge_right / float(disagree)) * 100.0, 2) if disagree else 0.0
    return {
        "total": total,
        "agree": agree,
        "disagree": disagree,
        "agreement_rate": agreement_rate,
        "disagreements": {
            "verdict_matched_label": verdict_right,
            "judge_matched_label": judge_right,
            "neither_matched_label": neither_right,
            "verdict_match_rate": verdict_win_rate,
            "judge_match_rate": judge_win_rate,
        },
    }


def render_agreement_markdown(stats: dict) -> str:
    d = stats["disagreements"]
    lines = [
        "# Verdict vs Judge Agreement Report",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total evaluated | {stats['total']} |",
        f"| Agreement count | {stats['agree']} |",
        f"| Disagreement count | {stats['disagree']} |",
        f"| Agreement rate | {stats['agreement_rate']:.2f}% |",
        "",
        "## Disagreement Resolution",
        "",
        "| Outcome | Count | Share of Disagreements |",
        "|---------|-------|------------------------|",
        f"| Verdict matched label | {d['verdict_matched_label']} | {d['verdict_match_rate']:.2f}% |",
        f"| Judge matched label | {d['judge_matched_label']} | {d['judge_match_rate']:.2f}% |",
        f"| Neither matched label | {d['neither_matched_label']} | — |",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", default="AGREEMENT.md")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    records = load_records(args.inputs)
    stats = compute_agreement(records)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(render_agreement_markdown(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
