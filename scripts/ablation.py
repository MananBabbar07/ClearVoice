import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from typing import Optional

import requests
from dotenv import dotenv_values

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFLIGHT_MODEL = "openai/gpt-oss-120b"

CONFIG_MAP: dict[str, dict[str, str]] = {
    "baseline": {"QUERY_REWRITE": "0"},
    "rewrite_only": {"QUERY_REWRITE": "1"},
}

DEFAULT_CONFIGS = ["baseline", "rewrite_only"]

DEFAULT_DATASETS = [
    "benchmark_scifact.json",
    "benchmark_pubhealth.json",
]

STAGE_KEYS = ["decompose", "rewrite", "esearch", "efetch", "embed", "verdict_judge", "explain"]
GROQ_OK_RE = re.compile(r"api\.groq\.com/openai/v1/chat/completions.+200 OK")
GROQ_429_RE = re.compile(r"api\.groq\.com/openai/v1/chat/completions.+429")
QUOTA_RPD_RE = re.compile(r"requests per day|\bRPD\b", re.IGNORECASE)


def count_groq_calls(log_text: str) -> dict[str, int]:
    ok_count = 0
    rate_limit_count = 0
    for line in (log_text or "").splitlines():
        if GROQ_OK_RE.search(line):
            ok_count += 1
        elif GROQ_429_RE.search(line):
            rate_limit_count += 1
    return {"groq_calls_ok": ok_count, "groq_calls_429": rate_limit_count}


def has_daily_quota_error(log_text: str) -> bool:
    return bool(QUOTA_RPD_RE.search(log_text or ""))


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
    for key in ("GROQ_API_KEY", "NCBI_EMAIL", "NCBI_API_KEY"):
        if dot.get(key):
            env[key] = dot[key]
    env["QUERY_REWRITE"] = cfg.get("QUERY_REWRITE", "0")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_preflight(env: dict) -> tuple[bool, str]:
    status_flags = {key: bool(env.get(key)) for key in ("GROQ_API_KEY", "NCBI_EMAIL", "NCBI_API_KEY")}
    print(f"Preflight env present: {status_flags}")
    api_key = env.get("GROQ_API_KEY")
    if not api_key:
        return False, "GROQ_API_KEY is not set in subprocess env."
    try:
        from groq import Groq

        client = Groq(api_key=api_key, max_retries=0)
        client.chat.completions.create(
            model=PREFLIGHT_MODEL,
            messages=[{"role": "user", "content": "OK"}],
            max_tokens=16,
        )
        print(f"Preflight OK for model {PREFLIGHT_MODEL}")
        return True, ""
    except Exception as e:
        msg = str(e)
        if "401" in msg or "invalid_api_key" in msg.lower():
            return False, f"Preflight aborted (401 auth error): {msg}"
        if "429" in msg or "rate_limit" in msg.lower():
            return False, f"Preflight aborted (429 rate limit): {msg}"
        return False, f"Preflight aborted: {msg}"


def _normalize_per_claim(items: list) -> list[dict]:
    normalized: list[dict] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        normalized.append({
            "claim": item.get("claim", ""),
            "label": item.get("label", ""),
            "predicted": item.get("predicted", "ERROR"),
            "confidence": item.get("confidence", 0.0),
            "correct": bool(item.get("correct", False)),
            "top_similarity": item.get("top_similarity", 0.0),
            "latency": item.get("latency", 0.0),
            "timings": item.get("timings") if isinstance(item.get("timings"), dict) else {},
            "model_used": item.get("model_used") if isinstance(item.get("model_used"), dict) else {},
            "judge_derived_verdict": item.get("judge_derived_verdict", "INSUFFICIENT EVIDENCE"),
            "sub_claim_count": item.get("sub_claim_count", 0),
            "invalid": bool(item.get("invalid", False)),
            "error": item.get("error"),
        })
    return normalized


def _format_stage_timings(mean_timings: Optional[dict]) -> str:
    if not isinstance(mean_timings, dict) or not mean_timings:
        return "—"
    parts = [f"{k}={mean_timings.get(k, 0.0):.2f}s" for k in STAGE_KEYS if mean_timings.get(k, 0.0) > 0]
    return ", ".join(parts) if parts else "—"


def render_ablation_markdown(runs: list[dict], run_settings: Optional[str] = None) -> str:
    headline_runs = [
        r
        for r in runs
        if r.get("is_headline", r.get("dataset_type") != "curated (internal)")
    ]
    internal_runs = [
        r
        for r in runs
        if not r.get("is_headline", r.get("dataset_type") != "curated (internal)")
    ]

    lines = [
        "# ClearVoice Ablation Results",
        "",
    ]
    if run_settings:
        lines.extend([f"Run settings: {run_settings}", ""])
    lines.extend([
        "Headline results cover external benchmarks (`benchmark_scifact.json`, `benchmark_pubhealth.json`).",
        "`benchmark_claims.json` is marked **curated (internal)** and excluded from headline numbers.",
        "",
        (
            "| Config | Dataset | Status | Accuracy (95% Wilson CI) | Macro-F1 | Abstention | "
            "Mean (s) | p95 (s) | Groq OK / 429 | Stage Timings |"
        ),
        (
            "|--------|---------|--------|--------------------------|----------|------------|"
            "----------|---------|---------------|---------------|"
        ),
    ])
    for run in headline_runs:
        ci = run["wilson_ci_95"]
        lat = run["latency_seconds"]
        acc_str = f"{run['overall_accuracy']}% ({ci['lower']}%-{ci['upper']}%)"
        stage_str = _format_stage_timings(run.get("mean_timings"))
        groq_str = f"{run.get('groq_calls_ok', 0)} / {run.get('groq_calls_429', 0)}"
        status_str = run.get("status", "complete")
        lines.append(
            f"| `{run['CONFIG']}` | `{run['dataset']}` | {status_str} | {acc_str} | {run['macro_f1']} | "
            f"{run['abstention_rate']}% | {lat['avg']} | {lat['p95']} | {groq_str} | {stage_str} |"
        )

    if internal_runs:
        lines.extend([
            "",
            "## Curated (Internal) — Excluded from Headline Numbers",
            "",
            "| Config | Dataset | Status | Accuracy (95% Wilson CI) | Macro-F1 | Abstention | Mean (s) | p95 (s) |",
            "|--------|---------|--------|--------------------------|----------|------------|----------|---------|",
        ])
        for run in internal_runs:
            ci = run["wilson_ci_95"]
            lat = run["latency_seconds"]
            acc_str = f"{run['overall_accuracy']}% ({ci['lower']}%-{ci['upper']}%)"
            status_str = run.get("status", "complete")
            lines.append(
                f"| `{run['CONFIG']}` | `{run['dataset']}` (curated (internal)) | {status_str} | {acc_str} | "
                f"{run['macro_f1']} | {run['abstention_rate']}% | {lat['avg']} | {lat['p95']} |"
            )

    return "\n".join(lines) + "\n"


def save_report(
    output_json: str,
    output_md: str,
    config_names: list[str],
    datasets: list[str],
    runs: list[dict],
    run_settings: Optional[str] = None,
) -> dict:
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)
    import benchmark

    headline_datasets = [
        os.path.basename(d)
        for d in datasets
        if benchmark.classify_dataset(d) != "curated (internal)"
    ]
    report = {
        "run_settings": run_settings,
        "configs": [{"label": name, **CONFIG_MAP[name]} for name in config_names],
        "headline_datasets": headline_datasets,
        "runs": runs,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(render_ablation_markdown(runs, run_settings=run_settings))
    return report


def _read_log_slice(log_path: str, start_offset: int) -> tuple[str, int]:
    if not os.path.exists(log_path):
        return "", start_offset
    with open(log_path, encoding="utf-8", errors="replace") as f:
        f.seek(start_offset)
        chunk = f.read()
        return chunk, f.tell()


def _format_resume_command(
    config_names: list[str],
    datasets: list[str],
    limit: Optional[int],
    first: Optional[int],
    seed: int,
) -> str:
    parts = [
        "python scripts/ablation.py",
        "--configs",
        " ".join(config_names),
        "--datasets",
        " ".join(os.path.basename(d) for d in datasets),
        "--seed",
        str(seed),
    ]
    if limit is not None and limit > 0:
        parts.extend(["--limit", str(limit)])
    elif first is not None and first > 0:
        parts.extend(["--first", str(first)])
    parts.append("--resume")
    return " ".join(parts)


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
    first: Optional[int] = None,
    seed: int = 42,
    skip_preflight: bool = False,
) -> tuple[dict, int]:
    selected_configs = list(config_names) if config_names else list(DEFAULT_CONFIGS)
    resolved_datasets = list(datasets) if datasets else list(DEFAULT_DATASETS)
    for label in selected_configs:
        if label not in CONFIG_MAP:
            raise ValueError(f"Unknown ablation config: {label}")

    date_str = datetime.date.today().isoformat()
    limit_desc = f"stratified limit={limit}/label" if limit else (f"first={first}" if first else "full")
    run_settings = (
        f"date={date_str}, seed={seed}, {limit_desc}, "
        f"datasets={','.join(os.path.basename(d) for d in resolved_datasets)}"
    )

    if not skip_preflight:
        preflight_env = build_server_env(CONFIG_MAP[selected_configs[0]])
        ok, err_msg = run_preflight(preflight_env)
        if not ok:
            print(err_msg)
            return {}, 1

    api_url = f"http://{host}:{port}"
    log_dir = os.path.join(ROOT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    all_runs: list[dict] = []
    completed_keys = set()
    if resume and os.path.exists(output_json):
        with open(output_json, encoding="utf-8") as f:
            existing = json.load(f)
        for run in existing.get("runs") or []:
            if run.get("status", "complete") == "complete":
                all_runs.append(run)
                completed_keys.add((run.get("CONFIG"), run.get("dataset")))

    for label in selected_configs:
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
                    dataset_base = os.path.basename(dataset)
                    bench_log_path = os.path.join(log_dir, f"ablation_{label}_{dataset_base}.log")
                    per_claim_path = os.path.join(log_dir, f"{label}_{dataset_base}_per_claim.json")
                    tmp_out = os.path.join(ROOT_DIR, f"benchmark_results_{label}_{dataset_base}")
                    if os.path.exists(tmp_out):
                        os.remove(tmp_out)

                    log_start = os.path.getsize(server_log_path) if os.path.exists(server_log_path) else 0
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
                        "--seed",
                        str(seed),
                        "--server-log",
                        server_log_path,
                    ]
                    if limit is not None and limit > 0:
                        bench_cmd.extend(["--limit", str(limit)])
                    elif first is not None and first > 0:
                        bench_cmd.extend(["--first", str(first)])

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

                    log_slice, _ = _read_log_slice(server_log_path, log_start)
                    groq_counts = count_groq_calls(log_slice)
                    quota_hit = has_daily_quota_error(log_slice) or bench_rc == 2

                    if not os.path.exists(tmp_out):
                        if quota_hit:
                            summary = {
                                "CONFIG": label,
                                "dataset": dataset_base,
                                "dataset_type": "external",
                                "is_headline": True,
                                "status": "incomplete (quota)",
                                "total": 0,
                                "invalid_count": 0,
                                "correct": 0,
                                "errors": 0,
                                "overall_accuracy": 0.0,
                                "wilson_ci_95": {"lower": 0.0, "upper": 0.0},
                                "macro_f1": 0.0,
                                "abstention_rate": 0.0,
                                "latency_seconds": {"avg": 0.0, "p50": 0.0, "p95": 0.0},
                                "mean_timings": {},
                                "per_claim": [],
                                **groq_counts,
                            }
                            all_runs.append(summary)
                            report = save_report(
                                output_json,
                                output_md,
                                selected_configs,
                                resolved_datasets,
                                all_runs,
                                run_settings=run_settings,
                            )
                            print(f"STOPPED ({label}): daily quota hit before first claim completed.")
                            resume_cmd = _format_resume_command(
                                selected_configs, resolved_datasets, limit, first, seed
                            )
                            print("Resume:", resume_cmd)
                            return report, 2
                        raise RuntimeError(f"Benchmark failed for config '{label}' on '{dataset}' (rc={bench_rc})")

                    with open(tmp_out, encoding="utf-8") as f:
                        payload = json.load(f)
                    summary = dict(payload["summary"])
                    per_claim = _normalize_per_claim(payload.get("per_claim") or [])
                    status_val = "incomplete (quota)" if quota_hit else payload.get("status", "complete")
                    summary["status"] = status_val
                    summary["is_headline"] = summary.get("dataset_type") != "curated (internal)"
                    summary["per_claim"] = per_claim
                    summary["groq_calls_ok"] = groq_counts["groq_calls_ok"]
                    summary["groq_calls_429"] = groq_counts["groq_calls_429"]
                    with open(per_claim_path, "w", encoding="utf-8") as pf:
                        json.dump(per_claim, pf, indent=2)
                    all_runs.append(summary)
                    report = save_report(
                        output_json,
                        output_md,
                        selected_configs,
                        resolved_datasets,
                        all_runs,
                        run_settings=run_settings,
                    )
                    if status_val == "incomplete (quota)":
                        reason = payload.get("quota_stop_reason") or "daily quota limit (RPD) detected"
                        print(f"STOPPED ({label}): {reason}")
                        resume_cmd = _format_resume_command(
                            selected_configs, resolved_datasets, limit, first, seed
                        )
                        print("Resume:", resume_cmd)
                        return report, 2
                    completed_keys.add((label, dataset_base))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    report = save_report(
        output_json,
        output_md,
        selected_configs,
        resolved_datasets,
        all_runs,
        run_settings=run_settings,
    )
    return report, 0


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
    parser.add_argument("--first", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    datasets = list(args.datasets) if args.datasets else list(DEFAULT_DATASETS)
    if args.include_internal and "benchmark_claims.json" not in [os.path.basename(d) for d in datasets]:
        datasets.append("benchmark_claims.json")
    _, rc = run_ablation(
        config_names=args.configs,
        datasets=datasets,
        output_json=args.output,
        output_md=args.markdown,
        host=args.host,
        port=args.port,
        delay=args.delay,
        resume=args.resume,
        limit=args.limit,
        first=args.first,
        seed=args.seed,
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
