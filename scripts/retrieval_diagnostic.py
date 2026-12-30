import argparse
import json
import os
import random
import sys
from typing import Optional

from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT_DIR, "backend", "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

load_dotenv(override=True)


def stratified_sample(claims: list[dict], limit_per_label: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {}
    for item in claims:
        label = str(item.get("expected") or item.get("category") or "UNKNOWN")
        by_label.setdefault(label, []).append(item)

    sampled: list[dict] = []
    for label in sorted(by_label.keys()):
        pool = list(by_label[label])
        count = min(len(pool), limit_per_label)
        sampled.extend(rng.sample(pool, count) if count < len(pool) else pool)
    return sampled


def summarize_results(records: list[dict]) -> dict:
    by_label: dict[str, dict] = {}
    for rec in records:
        label = rec["label"]
        bucket = by_label.setdefault(
            label,
            {
                "n": 0,
                "zero_raw_pmids": 0,
                "zero_rewritten_pmids": 0,
                "zero_after_sim_filter": 0,
            },
        )
        bucket["n"] += 1
        if rec["raw_pmid_count"] == 0:
            bucket["zero_raw_pmids"] += 1
        if all(q["pmid_count"] == 0 for q in rec["rewritten_queries"]):
            bucket["zero_rewritten_pmids"] += 1
        if rec["above_sim_threshold"] == 0:
            bucket["zero_after_sim_filter"] += 1

    summary: dict[str, dict] = {}
    for label, stats in sorted(by_label.items()):
        n = stats["n"]
        summary[label] = {
            "n": n,
            "zero_raw_pmids": stats["zero_raw_pmids"],
            "zero_raw_pct": round((stats["zero_raw_pmids"] / float(n)) * 100.0, 2) if n else 0.0,
            "zero_rewritten_pmids": stats["zero_rewritten_pmids"],
            "zero_rewritten_pct": round((stats["zero_rewritten_pmids"] / float(n)) * 100.0, 2) if n else 0.0,
            "zero_after_sim_filter": stats["zero_after_sim_filter"],
            "zero_after_sim_pct": round((stats["zero_after_sim_filter"] / float(n)) * 100.0, 2) if n else 0.0,
        }
    return summary


def diagnose_dataset(dataset_path: str, limit: int, seed: int) -> dict:
    import retrieval
    from agents.query_rewriter import rewrite_query

    resolved_path = dataset_path if os.path.isabs(dataset_path) else os.path.join(ROOT_DIR, dataset_path)
    with open(resolved_path, encoding="utf-8") as f:
        claims = json.load(f)

    try:
        sim_threshold = float(os.getenv("SIM_THRESHOLD", "0.30"))
    except ValueError:
        sim_threshold = 0.30

    sampled = stratified_sample(claims, limit, seed)
    embedder = retrieval._get_embedder()
    records: list[dict] = []

    print(f"=== Retrieval Diagnostic: {os.path.basename(resolved_path)} (n={len(sampled)}, seed={seed}) ===")
    for idx, item in enumerate(sampled, 1):
        claim = item["claim"]
        label = str(item.get("expected") or item.get("category") or "UNKNOWN")

        raw_pmids = retrieval.search_pubmed_live(claim, max_results=20)
        raw_pmid_count = len(raw_pmids)

        rewritten = rewrite_query(claim).get("queries") or [claim]
        rewritten_stats: list[dict] = []
        merged_pmids: list[str] = []
        seen = set()
        for q in rewritten:
            pmids = retrieval.search_pubmed_live(q, max_results=20)
            rewritten_stats.append({"query": q, "pmid_count": len(pmids)})
            for pmid in pmids:
                ps = str(pmid)
                if ps not in seen:
                    seen.add(ps)
                    merged_pmids.append(ps)
                    if len(merged_pmids) >= 30:
                        break
            if len(merged_pmids) >= 30:
                break

        papers = retrieval.fetch_abstracts_live(merged_pmids) if merged_pmids else []
        above_threshold = 0
        top_3: list[dict] = []
        if papers:
            with retrieval._embed_lock:
                claim_emb = embedder.encode(claim).tolist()
                abs_embs = embedder.encode([p["abstract"] for p in papers], batch_size=16).tolist()
            scored = []
            for p, emb in zip(papers, abs_embs):
                sim = round(float(retrieval.cosine_similarity(claim_emb, emb)), 4)
                scored.append({"pmid": p["pmid"], "similarity": sim, "title": p["title"]})
            scored.sort(key=lambda x: x["similarity"], reverse=True)
            above_threshold = sum(1 for s in scored if s["similarity"] >= sim_threshold)
            top_3 = scored[:3]

        rec = {
            "id": item.get("id", idx),
            "claim": claim,
            "label": label,
            "raw_pmid_count": raw_pmid_count,
            "rewritten_queries": rewritten_stats,
            "merged_pmid_count": len(merged_pmids),
            "abstracts_after_length_filter": len(papers),
            "above_sim_threshold": above_threshold,
            "sim_threshold": sim_threshold,
            "top_3": top_3,
        }
        records.append(rec)
        top_str = ", ".join(f"{t['similarity']:.2f}" for t in top_3) if top_3 else "none"
        print(
            f"[{idx}/{len(sampled)}] {label:<21} | raw={raw_pmid_count:>2} | "
            f"rw={[q['pmid_count'] for q in rewritten_stats]} | abs={len(papers):>2} | "
            f"kept={above_threshold:>2} | top3=[{top_str}] | {claim[:70]}"
        )

    return {
        "dataset": os.path.basename(resolved_path),
        "limit_per_label": limit,
        "seed": seed,
        "sim_threshold": sim_threshold,
        "sample_size": len(records),
        "summary_by_label": summarize_results(records),
        "claims": records,
    }


def render_diagnostic_markdown(datasets_data: list[dict]) -> str:
    lines = [
        "# Retrieval Diagnostic Report",
        "",
        "Stratified sample diagnostic measuring PubMed retrieval recall and `SIM_THRESHOLD` filtering.",
        "",
    ]
    for data in datasets_data:
        heading = (
            f"## `{data['dataset']}` (n={data['sample_size']}, limit={data['limit_per_label']}/label, "
            f"seed={data['seed']}, threshold={data['sim_threshold']})"
        )
        lines.extend([
            heading,
            "",
            "| Label | n | Zero Raw PMIDs | Zero Rewritten PMIDs | Zero After Sim Filter |",
            "|-------|---|----------------|----------------------|-----------------------|",
        ])
        for label, s in data["summary_by_label"].items():
            lines.append(
                f"| `{label}` | {s['n']} | {s['zero_raw_pmids']} ({s['zero_raw_pct']}%) | "
                f"{s['zero_rewritten_pmids']} ({s['zero_rewritten_pct']}%) | "
                f"{s['zero_after_sim_filter']} ({s['zero_after_sim_pct']}%) |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="retrieval_diagnostic.json")
    parser.add_argument("--markdown", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    result = diagnose_dataset(args.dataset, args.limit, args.seed)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(render_diagnostic_markdown([result]))
    print(f"Saved diagnostic report to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
