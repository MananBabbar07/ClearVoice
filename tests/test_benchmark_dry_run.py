import json
import os
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import benchmark
from scripts import ablation


def test_benchmark_claims_schema_and_constraints():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    claims_file = os.path.join(root, "benchmark_claims.json")
    with open(claims_file, encoding="utf-8") as f:
        claims = json.load(f)
    assert len(claims) == 50

    valid_categories = {"true", "false", "misleading", "insufficient"}
    valid_verdicts = {"TRUE", "FALSE", "MISLEADING", "INSUFFICIENT EVIDENCE"}
    for item in claims:
        assert {"id", "claim", "expected", "category"}.issubset(item.keys())
        assert item["category"] in valid_categories
        assert item["expected"] in valid_verdicts

    original_10 = {
        "antibiotics can cure the flu": "FALSE",
        "exercise reduces risk of heart disease": "TRUE",
        "smoking causes lung cancer": "TRUE",
        "vitamin C prevents colds": "MISLEADING",
        "vaccines cause autism": "FALSE",
        "obesity is linked to type 2 diabetes": "TRUE",
        "drinking bleach cures infections": "FALSE",
        "high blood pressure increases stroke risk": "TRUE",
        "sugar causes diabetes": "MISLEADING",
        "stress causes high blood pressure": "MISLEADING",
    }
    claims_map = {c["claim"]: c["expected"] for c in claims}
    for claim_text, verdict in original_10.items():
        assert claims_map.get(claim_text) == verdict

    compound_count = sum(1 for c in claims if " and " in c["claim"].lower() or " or " in c["claim"].lower())
    assert compound_count >= 5


def test_benchmark_dry_run_against_mock_http_server(monkeypatch):
    responses_by_claim = {
        "claim one": {
            "verdict": "TRUE",
            "confidence": 0.9,
            "papers": [{"similarity": 0.81}],
            "judge": {"papers": [{"stance": "SUPPORTS"}]},
            "sub_results": [{"sub_claim": "claim one"}],
            "meta": {
                "model_used": {"verdict": ["openai/gpt-oss-120b"], "judge": ["openai/gpt-oss-20b"]},
                "timings": {"total": 1.2, "esearch": 0.3},
            },
            "cached": False,
        },
        "claim two": {
            "verdict": "TRUE",
            "confidence": 0.6,
            "papers": [{"similarity": 0.55}],
            "judge": {"papers": [{"stance": "SUPPORTS"}, {"stance": "CONTRADICTS"}]},
            "meta": {"model_used": {"verdict": ["m-v"], "judge": ["m-j"]}},
            "cached": False,
        },
        "claim three": {
            "verdict": "MISLEADING",
            "confidence": 0.7,
            "papers": [],
            "judge": {"papers": []},
            "cached": True,
        },
    }

    class MockHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            payload = responses_by_claim.get(body["claim"])
            if payload is None:
                self.send_response(500)
                self.end_headers()
                return
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    work_dir = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
    try:
        claims_path = os.path.join(work_dir, "claims.json")
        output_path = os.path.join(work_dir, "results.json")
        with open(claims_path, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {"id": 1, "claim": "claim one", "expected": "TRUE", "category": "true"},
                    {"id": 2, "claim": "claim two", "expected": "FALSE", "category": "false"},
                    {"id": 3, "claim": "claim three", "expected": "MISLEADING", "category": "misleading"},
                ],
                f,
            )

        monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("BENCHMARK_CLAIMS_PATH", claims_path)
        monkeypatch.setenv("BENCHMARK_OUTPUT", output_path)
        monkeypatch.setenv("BENCHMARK_DELAY", "0")
        monkeypatch.setenv("BENCHMARK_RETRY_DELAY", "0")
        monkeypatch.setenv("BASELINE_ACCURACY", "60")

        exit_ok = benchmark.main(["--label", "baseline"])
        assert exit_ok == 0
        assert os.path.exists(output_path)

        with open(output_path, encoding="utf-8") as f:
            report = json.load(f)
        assert report["CONFIG"] == "baseline"
        summary = report["summary"]
        assert summary["CONFIG"] == "baseline"
        assert summary["total"] == 3
        assert summary["correct"] == 2
        assert summary["overall_accuracy"] == 66.67
        assert summary["wilson_ci_95"] == benchmark.wilson_ci(2, 3)
        assert summary["abstention_rate"] == 0.0
        assert summary["cache_counts"] == {"cached": 1, "uncached": 2}
        assert "macro_f1" in summary
        assert "per_class_metrics" in summary
        assert summary["per_category_accuracy"]["true"]["accuracy"] == 100.0
        assert summary["per_category_accuracy"]["false"]["accuracy"] == 0.0
        assert summary["confusion_matrix"]["FALSE"]["TRUE"] == 1
        assert {"avg", "p50", "p95"} == set(summary["latency_seconds"].keys())
        assert len(report["results"]) == 3
        assert len(report["per_claim"]) == 3
        pc0 = report["per_claim"][0]
        assert pc0["verdict_model"] == "openai/gpt-oss-120b"
        assert pc0["judge_model"] == "openai/gpt-oss-20b"
        assert pc0["judge_derived_verdict"] == "TRUE"
        assert pc0["sub_claim_count"] == 1
        assert pc0["timings"]["esearch"] == 0.3
        assert report["per_claim"][1]["judge_derived_verdict"] == "MISLEADING"
        assert report["per_claim"][2]["judge_derived_verdict"] == "INSUFFICIENT EVIDENCE"

        monkeypatch.setenv("BASELINE_ACCURACY", "80")
        exit_fail = benchmark.main(["--label", "baseline"])
        assert exit_fail == 1
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(work_dir, ignore_errors=True)


def test_wilson_ci_known_values():
    assert benchmark.wilson_ci(0, 0) == {"lower": 0.0, "upper": 0.0}
    assert benchmark.wilson_ci(9, 10) == {"lower": 59.58, "upper": 98.21}
    assert benchmark.wilson_ci(50, 100) == {"lower": 40.38, "upper": 59.62}


def test_per_class_metrics_and_macro_f1_on_fixed_matrix():
    matrix = {
        "TRUE": {"TRUE": 8, "FALSE": 2, "MISLEADING": 0, "INSUFFICIENT EVIDENCE": 0, "ERROR": 0},
        "FALSE": {"TRUE": 1, "FALSE": 7, "MISLEADING": 0, "INSUFFICIENT EVIDENCE": 2, "ERROR": 0},
        "MISLEADING": {"TRUE": 0, "FALSE": 0, "MISLEADING": 0, "INSUFFICIENT EVIDENCE": 0, "ERROR": 0},
        "INSUFFICIENT EVIDENCE": {"TRUE": 1, "FALSE": 1, "MISLEADING": 0, "INSUFFICIENT EVIDENCE": 8, "ERROR": 0},
    }
    metrics = benchmark.compute_classification_metrics(matrix)
    assert metrics["per_class"]["TRUE"] == {"precision": 0.8, "recall": 0.8, "f1": 0.8, "support": 10}
    assert metrics["per_class"]["FALSE"] == {"precision": 0.7, "recall": 0.7, "f1": 0.7, "support": 10}
    assert metrics["per_class"]["INSUFFICIENT EVIDENCE"] == {
        "precision": 0.8,
        "recall": 0.8,
        "f1": 0.8,
        "support": 10,
    }
    assert metrics["per_class"]["MISLEADING"]["support"] == 0
    assert metrics["macro_f1"] == round((0.8 + 0.7 + 0.8) / 3.0, 4)


def test_ablation_markdown_excludes_internal_dataset_from_headline():
    assert benchmark.classify_dataset("benchmark_claims.json") == "curated (internal)"
    assert benchmark.classify_dataset("benchmark_scifact.json") == "external"

    runs = [
        {
            "CONFIG": "baseline",
            "dataset": "benchmark_scifact.json",
            "dataset_type": "external",
            "overall_accuracy": 70.0,
            "wilson_ci_95": {"lower": 57.5, "upper": 80.1},
            "macro_f1": 0.69,
            "abstention_rate": 10.0,
            "latency_seconds": {"avg": 5.2, "p95": 8.5},
            "mean_timings": {"esearch": 0.4, "verdict_judge": 2.1},
            "cache_counts": {"cached": 0, "uncached": 60},
        },
        {
            "CONFIG": "baseline",
            "dataset": "benchmark_claims.json",
            "dataset_type": "curated (internal)",
            "overall_accuracy": 90.0,
            "wilson_ci_95": {"lower": 78.6, "upper": 95.7},
            "macro_f1": 0.89,
            "abstention_rate": 2.0,
            "latency_seconds": {"avg": 4.1, "p95": 7.1},
            "cache_counts": {"cached": 0, "uncached": 50},
        },
    ]
    md = ablation.render_ablation_markdown(runs)
    headline_part, internal_part = md.split("## Curated (Internal)")
    assert "benchmark_scifact.json" in headline_part
    assert "benchmark_claims.json" not in headline_part.split("Curated")[0].split("|--------|")[-1]
    assert "benchmark_claims.json" in internal_part
    assert "curated (internal)" in internal_part


def test_ablation_save_report_no_duplicate_headline_runs(tmp_path):
    out_json = str(tmp_path / "ablation_results.json")
    out_md = str(tmp_path / "ABLATION.md")
    runs = [
        {
            "CONFIG": "baseline",
            "dataset": "benchmark_scifact.json",
            "dataset_type": "external",
            "is_headline": True,
            "overall_accuracy": 70.0,
            "wilson_ci_95": {"lower": 57.5, "upper": 80.1},
            "macro_f1": 0.69,
            "abstention_rate": 10.0,
            "latency_seconds": {"avg": 5.0, "p95": 8.5},
            "mean_timings": {"esearch": 0.5},
            "per_claim": [{"claim": "c1", "label": "TRUE", "predicted": "TRUE"}],
        }
    ]
    ablation.save_report(out_json, out_md, ["baseline"], ["benchmark_scifact.json"], runs)
    saved = json.loads(open(out_json, encoding="utf-8").read())
    assert "headline_runs" not in saved
    assert len(saved["runs"]) == 1
    assert saved["runs"][0]["is_headline"] is True
    assert saved["runs"][0]["per_claim"][0]["claim"] == "c1"


def test_stratified_limit_determinism():
    claims = [
        {"id": i, "claim": f"t{i}", "expected": "TRUE", "category": "true"} for i in range(1, 11)
    ] + [
        {"id": 100 + i, "claim": f"f{i}", "expected": "FALSE", "category": "false"} for i in range(1, 11)
    ] + [
        {"id": 200 + i, "claim": f"u{i}", "expected": "INSUFFICIENT EVIDENCE", "category": "insufficient"}
        for i in range(1, 11)
    ]
    s1 = benchmark.stratified_limit_claims(claims, 3, seed=42)
    s2 = benchmark.stratified_limit_claims(claims, 3, seed=42)
    assert [c["id"] for c in s1] == [c["id"] for c in s2]
    assert len(s1) == 9
    assert sum(1 for c in s1 if c["expected"] == "TRUE") == 3
    assert sum(1 for c in s1 if c["expected"] == "FALSE") == 3
    assert sum(1 for c in s1 if c["expected"] == "INSUFFICIENT EVIDENCE") == 3


def test_invalid_claim_exclusion_from_metrics():
    results = [
        {"expected": "TRUE", "predicted": "TRUE", "category": "true", "correct": True, "time_seconds": 1.0},
        {"expected": "FALSE", "predicted": "FALSE", "category": "false", "correct": True, "time_seconds": 2.0},
        {
            "expected": "TRUE",
            "predicted": "ERROR",
            "category": "true",
            "correct": False,
            "time_seconds": 0.5,
            "invalid": True,
        },
    ]
    summary = benchmark.compute_summary(results, 0.0, "http://127.0.0.1:8000")
    assert summary["total"] == 2
    assert summary["invalid_count"] == 1
    assert summary["correct"] == 2
    assert summary["errors"] == 0
    assert summary["overall_accuracy"] == 100.0
    assert summary["macro_f1"] == 1.0
    assert summary["per_category_accuracy"]["true"]["total"] == 1


def test_quota_stop_path_and_groq_call_counter(tmp_path, monkeypatch):
    sample_log = "\n".join([
        'INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 200 OK"',
        'INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 200 OK"',
        (
            'INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions '
            '"HTTP/1.1 429 Too Many Requests"'
        ),
        "Rate limit reached on requests per day (RPD): Limit 100, Used 100",
    ])
    counts = ablation.count_groq_calls(sample_log)
    assert counts == {"groq_calls_ok": 2, "groq_calls_429": 1}
    assert ablation.has_daily_quota_error(sample_log) is True
    assert benchmark.has_daily_quota_error(sample_log) is True

    log_file = tmp_path / "server.log"
    log_file.write_text("", encoding="utf-8")
    claims_file = tmp_path / "claims.json"
    claims_file.write_text(
        json.dumps([
            {"id": 1, "claim": "c1", "expected": "TRUE", "category": "true"},
            {"id": 2, "claim": "c2", "expected": "FALSE", "category": "false"},
            {"id": 3, "claim": "c3", "expected": "TRUE", "category": "true"},
        ]),
        encoding="utf-8",
    )
    out_file = tmp_path / "out.json"

    def fake_verify(claim, api_url, retries=3, retry_delay=5.0, timeout=120.0):
        if claim == "c2":
            log_file.write_text(sample_log, encoding="utf-8")
            return None, "Error 429 requests per day (RPD)"
        return {"verdict": "TRUE", "confidence": 0.9, "papers": [{"similarity": 0.7}]}, None

    monkeypatch.setattr(benchmark, "verify_claim", fake_verify)
    payload = benchmark.run_benchmark(
        claims_path=str(claims_file),
        output_path=str(out_file),
        api_url="http://127.0.0.1:8000",
        delay=0,
        server_log_path=str(log_file),
    )
    assert payload["status"] == "incomplete (quota)"
    assert len(payload["per_claim"]) == 2
    assert payload["per_claim"][1]["invalid"] is True
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["invalid_count"] == 1
    assert payload["summary"]["overall_accuracy"] == 100.0
