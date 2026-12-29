import argparse
import json
import os
import subprocess
import sys
import time
from typing import Optional

import requests
from dotenv import dotenv_values

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG_MAP: dict[str, dict[str, str]] = {
    "baseline": {"QUERY_REWRITE": "0", "RERANK": "0", "EVIDENCE_WEIGHTING": "0"},
    "rewrite_only": {"QUERY_REWRITE": "1", "RERANK": "0", "EVIDENCE_WEIGHTING": "0"},
    "rerank_only": {"QUERY_REWRITE": "0", "RERANK": "1", "EVIDENCE_WEIGHTING": "0"},
    "both": {"QUERY_REWRITE": "1", "RERANK": "1", "EVIDENCE_WEIGHTING": "0"},
    "retrieval_best": {"QUERY_REWRITE": "1", "RERANK": "1", "EVIDENCE_WEIGHTING": "0"},
    "plus_weighting": {"QUERY_REWRITE": "1", "RERANK": "1", "EVIDENCE_WEIGHTING": "1"},
    "plus_alt_judge": {"QUERY_REWRITE": "1", "RERANK": "1", "EVIDENCE_WEIGHTING": "1", "USE_ALT_JUDGE": "1"},
}

DEFAULT_CONFIGS = ["baseline", "rewrite_only", "rerank_only", "both"]

DEFAULT_DATASETS = [
    "benchmark_scifact.json",
    "benchmark_pubhealth.json",
]

STAGE_KEYS = ["decompose", "rewrite", "esearch", "efetch", "embed", "rerank", "verdict_judge", "explain"]


def wait_for_server(api_url: str, timeout_seconds: int = 180) -> bool:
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


def build_server_env(cfg: dict[str, str]) -> dict:
    dot_path = os.path.join(ROOT_DIR, ".env")
    dot = dotenv_values(dot_path) if os.path.exists(dot_path) else {}
    env = os.environ.copy()
    env.pop("REDIS_URL", None)
    for key in ("GROQ_API_KEY", "NCBI_EMAIL", "NCBI_API_KEY", "ALT_JUDGE_MODELS"):
        if key not in env and dot.get(key):
            env[key] = dot[key]
    env["QUERY_REWRITE"] = cfg.get("QUERY_REWRITE", "0")
    env["RERANK"] = cfg.get("RERANK", "0")
    env["EVIDENCE_WEIGHTING"] = cfg.get("EVIDENCE_WEIGHTING", "0")
    if cfg.get("USE_ALT_JUDGE") == "1":
        alt_models = env.get("ALT_JUDGE_MODELS", "").strip()
        if alt_models:
            env["JUDGE_MODELS"] = alt_models
    else:
        env.pop("JUDGE_MODELS", None)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _format_stage_timings(mean_timings: Optional[dict]) -> str:
    if not isinstance(mean_timings, dict) or not mean_timings:
        return "—"
    parts = [f"{k}={mean_timings.get(k, 0.0):.2f}s" for k in STAGE_KEYS if mean_timings.get(k, 0.0) > 0]
    return ", ".join(parts) if parts else "—"


def render_ablation_markdown(runs: list[dict]) -> str:
    headline_runs = [r for r in runs if r.get("dataset_type") != "curated (internal)"]
    internal_runs = [r for r in runs if r.get("dataset_type") == "curated (internal)"]

    lines = [
        "# ClearVoice Ablation Results",
        "",
        "Headline results cover external benchmarks (`benchmark_scifact.json`, `benchmark_pubhealth.json`).",
        "`benchmark_claims.json` is marked **curated (internal)** and excluded from headline numbers.",
        "Calibration is reported separately in `CALIBRATION.md`.",
        "",
        "| Config | Dataset | Accuracy (95% Wilson CI) | Macro-F1 | Abstention | Mean (s) | p95 (s) | Stage Timings |",
        "|--------|---------|--------------------------|----------|------------|----------|---------|---------------|",
    ]
    for run in headline_runs:
        ci = run["wilson_ci_95"]
        lat = run["latency_seconds"]
        acc_str = f"{run['overall_accuracy']}% ({ci['lower']}%-{ci['upper']}%)"
        stage_str = _format_stage_timings(run.get("mean_timings"))
        lines.append(
            f"| `{run['CONFIG']}` | `{run['dataset']}` | {acc_str} | {run['macro_f1']} | "
            f"{run['abstention_rate']}% | {lat['avg']} | {lat['p95']} | {stage_str} |"
        )

    if internal_runs:
        lines.extend([
            "",
            "## Curated (Internal) — Excluded from Headline Numbers",
            "",
            "| Config | Dataset | Accuracy (95% Wilson CI) | Macro-F1 | Abstention | Mean (s) | p95 (s) |",
            "|--------|---------|--------------------------|----------|------------|----------|---------|",
        ])
        for run in internal_runs:
            ci = run["wilson_ci_95"]
            lat = run["latency_seconds"]
            acc_str = f"{run['overall_accuracy']}% ({ci['lower']}%-{ci['upper']}%)"
            lines.append(
                f"| `{run['CONFIG']}` | `{run['dataset']}` (curated (internal)) | {acc_str} | "
                f"{run['macro_f1']} | {run['abstention_rate']}% | {lat['avg']} | {lat['p95']} |"
            )

    return "\n".join(lines) + "\n"


def _save_report(output_json: str, output_md: str, config_names: list[str], datasets: list[str], runs: list[dict]):
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)
    import benchmark

    headline_runs = [r for r in runs if r.get("dataset_type") != "curated (internal)"]
    headline_datasets = [
        os.path.basename(d)
        for d in datasets
        if benchmark.classify_dataset(d) != "curated (internal)"
    ]
    report = {
        "configs": [{"label": name, **CONFIG_MAP[name]} for name in config_names],
        "headline_datasets": headline_datasets,
        "runs": runs,
        "headline_runs": headline_runs,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(render_ablation_markdown(runs))
    return report


def run_ablation(
    config_names: Optional[list[str]] = None,
    datasets: Optional[list[str]] = None,
    output_json: str = "ablation_results.json",
    output_md: str = "ABLATION.md",
    host: str = "127.0.0.1",
    port: int = 8000,
    delay: float = 5.0,
    resume: bool = False,
    limit: Optional[int] = None,
) -> dict:
    selected_configs = list(config_names) if config_names else list(DEFAULT_CONFIGS)
    resolved_datasets = list(datasets) if datasets else list(DEFAULT_DATASETS)
    api_url = f"http://{host}:{port}"
    log_dir = os.path.join(ROOT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    all_runs: list[dict] = []
    completed_keys = set()
    if resume and os.path.exists(output_json):
        with open(output_json, encoding="utf-8") as f:
            existing = json.load(f)
        all_runs = list(existing.get("runs") or [])
        for run in all_runs:
            completed_keys.add((run.get("CONFIG"), run.get("dataset")))

    for label in selected_configs:
        if label not in CONFIG_MAP:
            raise ValueError(f"Unknown ablation config: {label}")
        pending_datasets = [
            d for d in resolved_datasets if (label, os.path.basename(d)) not in completed_keys
        ]
        if not pending_datasets:
            print(f"Skipping completed config '{label}'")
            continue

        cfg = CONFIG_MAP[label]
        env = build_server_env(cfg)
        server_log_path = os.path.join(log_dir, f"ablation_{label}_server.log")
        server_cmd = [
            sys.executable,
            "-c",
            (
                "import dotenv; "
                "dotenv.load_dotenv = lambda *a, **k: False; "
                "import uvicorn; "
                f"uvicorn.run('backend.main:app', host='{host}', port={port})"
            ),
        ]

        with open(server_log_path, "w", encoding="utf-8") as server_log:
            proc = subprocess.Popen(
                server_cmd,
                cwd=ROOT_DIR,
                env=env,
                stdout=server_log,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name != "nt"),
            )
            try:
                if not wait_for_server(api_url):
                    raise RuntimeError(f"Server failed to start for config '{label}'")

                for dataset in pending_datasets:
                    dataset_path = dataset if os.path.isabs(dataset) else os.path.join(ROOT_DIR, dataset)
                    bench_log_path = os.path.join(
                        log_dir,
                        f"ablation_{label}_{os.path.basename(dataset)}.log",
                    )
                    tmp_out = os.path.join(ROOT_DIR, f"benchmark_results_{label}_{os.path.basename(dataset)}")
                    bench_env = os.environ.copy()
                    bench_env["BENCHMARK_DELAY"] = str(delay)
                    bench_env["API_URL"] = api_url
                    bench_cmd = [
                        sys.executable,
                        "benchmark.py",
                        "--label",
                        label,
                        "--claims",
                        dataset_path,
                        "--output",
                        tmp_out,
                        "--api-url",
                        api_url,
                    ]
                    if limit is not None and limit > 0:
                        bench_cmd.extend(["--limit", str(limit)])
                    with open(bench_log_path, "w", encoding="utf-8") as bench_log:
                        bench_proc = subprocess.Popen(
                            bench_cmd,
                            cwd=ROOT_DIR,
                            env=bench_env,
                            stdout=bench_log,
                            stderr=subprocess.STDOUT,
                            start_new_session=(os.name != "nt"),
                        )
                        bench_rc = bench_proc.wait()
                    if bench_rc != 0 and not os.path.exists(tmp_out):
                        raise RuntimeError(f"Benchmark failed for config '{label}' on '{dataset}' (rc={bench_rc})")
                    with open(tmp_out, encoding="utf-8") as f:
                        payload = json.load(f)
                    all_runs.append(payload["summary"])
                    completed_keys.add((label, os.path.basename(dataset)))
                    _save_report(output_json, output_md, selected_configs, resolved_datasets, all_runs)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    return _save_report(output_json, output_md, selected_configs, resolved_datasets, all_runs)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--include-internal", action="store_true")
    parser.add_argument("--output", default="ablation_results.json")
    parser.add_argument("--markdown", default="ABLATION.md")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    datasets = list(args.datasets) if args.datasets else list(DEFAULT_DATASETS)
    if args.include_internal and "benchmark_claims.json" not in [os.path.basename(d) for d in datasets]:
        datasets.append("benchmark_claims.json")
    run_ablation(
        config_names=args.configs,
        datasets=datasets,
        output_json=args.output,
        output_md=args.markdown,
        host=args.host,
        port=args.port,
        delay=args.delay,
        resume=args.resume,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
