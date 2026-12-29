import argparse
import json
import os
import subprocess
import sys
import time
from typing import Optional

import requests

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIGS: list[dict[str, str]] = [
    {"label": "baseline", "QUERY_REWRITE": "0", "RERANK": "0"},
    {"label": "rewrite_only", "QUERY_REWRITE": "1", "RERANK": "0"},
    {"label": "rerank_only", "QUERY_REWRITE": "0", "RERANK": "1"},
    {"label": "both", "QUERY_REWRITE": "1", "RERANK": "1"},
]

DEFAULT_DATASETS = [
    "benchmark_scifact.json",
    "benchmark_pubhealth.json",
]


def wait_for_server(api_url: str, timeout_seconds: int = 120) -> bool:
    deadline = time.time() + timeout_seconds
    health_url = f"{api_url.rstrip('/')}/health"
    while time.time() < deadline:
        try:
            resp = requests.get(health_url, timeout=3)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def flush_redis_if_configured() -> None:
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return
    import redis

    client = redis.Redis.from_url(redis_url)
    client.flushdb()


def render_ablation_markdown(runs: list[dict]) -> str:
    headline_runs = [r for r in runs if r.get("dataset_type") != "curated (internal)"]
    internal_runs = [r for r in runs if r.get("dataset_type") == "curated (internal)"]

    lines = [
        "# ClearVoice Ablation Results",
        "",
        "Headline results cover external benchmarks (`benchmark_scifact.json`, `benchmark_pubhealth.json`).",
        "`benchmark_claims.json` is marked **curated (internal)** and excluded from headline numbers.",
        "",
        "| Config | Dataset | Accuracy (95% Wilson CI) | Macro-F1 | Abstention | p95 Latency (s) | Cached / Uncached |",
        "|--------|---------|--------------------------|----------|------------|-----------------|-------------------|",
    ]
    for run in headline_runs:
        ci = run["wilson_ci_95"]
        cache_counts = run["cache_counts"]
        acc_str = f"{run['overall_accuracy']}% ({ci['lower']}%-{ci['upper']}%)"
        lines.append(
            f"| `{run['CONFIG']}` | `{run['dataset']}` | {acc_str} | {run['macro_f1']} | "
            f"{run['abstention_rate']}% | {run['latency_seconds']['p95']} | "
            f"{cache_counts['cached']} / {cache_counts['uncached']} |"
        )

    if internal_runs:
        lines.extend([
            "",
            "## Curated (Internal) — Excluded from Headline Numbers",
            "",
            "| Config | Dataset | Accuracy (95% Wilson CI) | Macro-F1 | Abstention | p95 Latency (s) |",
            "|--------|---------|--------------------------|----------|------------|-----------------|",
        ])
        for run in internal_runs:
            ci = run["wilson_ci_95"]
            acc_str = f"{run['overall_accuracy']}% ({ci['lower']}%-{ci['upper']}%)"
            lines.append(
                f"| `{run['CONFIG']}` | `{run['dataset']}` (curated (internal)) | {acc_str} | "
                f"{run['macro_f1']} | {run['abstention_rate']}% | {run['latency_seconds']['p95']} |"
            )

    return "\n".join(lines) + "\n"


def run_ablation(
    datasets: Optional[list[str]] = None,
    output_json: str = "ablation_results.json",
    output_md: str = "ABLATION.md",
    host: str = "127.0.0.1",
    port: int = 8000,
    delay: float = 5.0,
    flush_redis: bool = True,
) -> dict:
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)
    import benchmark

    resolved_datasets = datasets if datasets else list(DEFAULT_DATASETS)
    api_url = f"http://{host}:{port}"
    all_runs: list[dict] = []

    for cfg in CONFIGS:
        label = cfg["label"]
        env = os.environ.copy()
        env["QUERY_REWRITE"] = cfg["QUERY_REWRITE"]
        env["RERANK"] = cfg["RERANK"]

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                host,
                "--port",
                str(port),
            ],
            cwd=ROOT_DIR,
            env=env,
        )
        try:
            if not wait_for_server(api_url):
                raise RuntimeError(f"Server failed to start for config '{label}'")

            for dataset in resolved_datasets:
                dataset_path = dataset if os.path.isabs(dataset) else os.path.join(ROOT_DIR, dataset)
                if flush_redis:
                    flush_redis_if_configured()
                tmp_out = os.path.join(ROOT_DIR, f"benchmark_results_{label}_{os.path.basename(dataset)}")
                payload = benchmark.run_benchmark(
                    claims_path=dataset_path,
                    output_path=tmp_out,
                    api_url=api_url,
                    delay=delay,
                    label=label,
                )
                all_runs.append(payload["summary"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    headline_runs = [r for r in all_runs if r.get("dataset_type") != "curated (internal)"]
    headline_datasets = [
        os.path.basename(d)
        for d in resolved_datasets
        if benchmark.classify_dataset(d) != "curated (internal)"
    ]
    report = {
        "configs": CONFIGS,
        "headline_datasets": headline_datasets,
        "runs": all_runs,
        "headline_runs": headline_runs,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(render_ablation_markdown(all_runs))

    print(f"Wrote {output_json} and {output_md}")
    return report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--include-internal", action="store_true")
    parser.add_argument("--output", default="ablation_results.json")
    parser.add_argument("--markdown", default="ABLATION.md")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--no-flush", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    datasets = list(args.datasets) if args.datasets else list(DEFAULT_DATASETS)
    if args.include_internal and "benchmark_claims.json" not in [os.path.basename(d) for d in datasets]:
        datasets.append("benchmark_claims.json")
    run_ablation(
        datasets=datasets,
        output_json=args.output,
        output_md=args.markdown,
        host=args.host,
        port=args.port,
        delay=args.delay,
        flush_redis=not args.no_flush,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
