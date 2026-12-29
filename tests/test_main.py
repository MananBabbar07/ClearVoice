import ast
import importlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import backend.main as main_module


def _sample_papers(pmid: str = "12345"):
    return [
        {
            "pmid": pmid,
            "title": "Sample Clinical Study",
            "journal": "BMJ",
            "year": 2024,
            "abstract": "Detailed randomized study abstract " * 5,
            "similarity": 0.82,
            "study_type": "Randomized Controlled Trial",
            "publication_types": ["Randomized Controlled Trial"],
        }
    ]


def _patch_happy_pipeline(monkeypatch, pmid: str = "555"):
    monkeypatch.setattr(main_module, "get_similar_papers", lambda _c, queries=None, timings=None: _sample_papers(pmid))
    monkeypatch.setattr(main_module, "rewrite_query", lambda sc: {"queries": [f"{sc} pubmed"], "model_used": "m-rw"})
    monkeypatch.setattr(
        main_module,
        "get_verdict",
        lambda _c, _p: {
            "verdict": "TRUE",
            "confidence": 0.9,
            "explanation": "Supported",
            "citations": [],
            "model_used": "openai/gpt-oss-120b",
        },
    )
    monkeypatch.setattr(
        main_module,
        "judge_papers",
        lambda _c, _p: {
            "papers": [{"pmid": pmid, "stance": "SUPPORTS"}],
            "overall_quality": "HIGH",
            "quality_explanation": "Good",
            "model_used": "openai/gpt-oss-20b",
        },
    )
    monkeypatch.setattr(
        main_module,
        "explain_verdict",
        lambda **_kw: {
            "plain_english": "Yes",
            "takeaway": "Keep moving",
            "evidence_strength": "Strong",
            "model_used": "openai/gpt-oss-120b",
        },
    )


def test_load_dotenv_runs_before_retrieval_and_groq_imports():
    source = Path(main_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    load_line = None
    first_local_import = None
    local_modules = ("retrieval", "verify", "agents.judge", "agents.decomposer", "agents.explainer")
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id == "load_dotenv":
                load_line = node.lineno
        if isinstance(node, ast.ImportFrom) and node.module in local_modules:
            if first_local_import is None:
                first_local_import = node.lineno
    assert load_line is not None
    assert first_local_import is not None
    assert load_line < first_local_import


def test_normalize_cache_key():
    assert main_module.normalize_cache_key("  Vitamin C   prevents COLDS!! ") == "v2:vitamin c prevents colds"
    assert main_module.normalize_cache_key("Smoking causes cancer?...") == "v2:smoking causes cancer"


def test_parse_rate_limit_and_api_keys():
    assert main_module.parse_rate_limit("25") == 25
    assert main_module.parse_rate_limit("0") == 10
    assert main_module.parse_rate_limit("-5") == 10
    assert main_module.parse_rate_limit("invalid") == 10
    assert main_module.parse_api_keys("k1, k2 , ,") == {"k1", "k2"}
    assert main_module.parse_api_keys("") == set()


def _cors_origins_from_middleware() -> list:
    for mw in main_module.app.user_middleware:
        if mw.cls.__name__ == "CORSMiddleware":
            return list(mw.kwargs.get("allow_origins", []))
    return []


def test_cors_allowed_origins_parsing(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com, http://localhost:5173 ")
    monkeypatch.delenv("ENV", raising=False)
    importlib.reload(main_module)
    assert main_module.allowed_origins == ["https://app.example.com", "http://localhost:5173"]
    assert _cors_origins_from_middleware() == ["https://app.example.com", "http://localhost:5173"]

    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    importlib.reload(main_module)
    assert main_module.allowed_origins == []
    assert _cors_origins_from_middleware() == []

    monkeypatch.setenv("ENV", "prod")
    importlib.reload(main_module)
    assert main_module.allowed_origins == []
    assert _cors_origins_from_middleware() == []

    monkeypatch.setenv("ENV", "dev")
    importlib.reload(main_module)
    assert main_module.allowed_origins == ["http://localhost:5173"]
    assert _cors_origins_from_middleware() == ["http://localhost:5173"]


def test_api_key_auth_and_public_endpoints(client, monkeypatch):
    _patch_happy_pipeline(monkeypatch)
    monkeypatch.setattr(main_module, "api_keys", {"secret-a", "secret-b"})

    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200

    assert client.post("/verify", json={"claim": "exercise helps heart"}).status_code == 401
    assert (
        client.post("/verify", json={"claim": "exercise helps heart"}, headers={"X-API-Key": "wrong"}).status_code
        == 401
    )

    ok_resp = client.post("/verify", json={"claim": "exercise helps heart"}, headers={"X-API-Key": "secret-b"})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["meta"]["disclaimer"] == main_module.DISCLAIMER

    monkeypatch.setattr(main_module, "api_keys", set())
    dev_resp = client.post("/verify", json={"claim": "exercise helps heart"})
    assert dev_resp.status_code == 200


def test_rate_limiting_per_key_and_per_ip_and_429(client, fake_redis, monkeypatch):
    _patch_happy_pipeline(monkeypatch)
    monkeypatch.setattr(main_module, "api_keys", {"key-1", "key-2"})
    monkeypatch.setattr(main_module, "rate_limit_per_min", 2)

    assert client.post("/verify", json={"claim": "claim one"}, headers={"X-API-Key": "key-1"}).status_code == 200
    assert client.post("/verify", json={"claim": "claim two"}, headers={"X-API-Key": "key-1"}).status_code == 200
    blocked = client.post("/verify", json={"claim": "claim three"}, headers={"X-API-Key": "key-1"})
    assert blocked.status_code == 429
    retry_after = int(blocked.headers["Retry-After"])
    assert 1 <= retry_after <= 60

    rl_keys = fake_redis.keys("rl:key:*")
    assert len(rl_keys) == 1
    assert 0 < fake_redis.ttl(rl_keys[0]) <= 60

    other_key = client.post("/verify", json={"claim": "claim one"}, headers={"X-API-Key": "key-2"})
    assert other_key.status_code == 200

    monkeypatch.setattr(main_module, "api_keys", set())
    xff_a = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
    xff_b = {"X-Forwarded-For": "203.0.113.20, 10.0.0.1"}
    assert client.post("/verify", json={"claim": "ip claim one"}, headers=xff_a).status_code == 200
    assert client.post("/verify", json={"claim": "ip claim two"}, headers=xff_a).status_code == 200
    ip_blocked = client.post("/verify", json={"claim": "ip claim three"}, headers=xff_a)
    assert ip_blocked.status_code == 429
    assert "Retry-After" in ip_blocked.headers
    assert client.post("/verify", json={"claim": "ip claim one"}, headers=xff_b).status_code == 200

    assert client.post("/verify", json={"claim": "fallback one"}).status_code == 200
    assert client.post("/verify", json={"claim": "fallback two"}).status_code == 200
    assert client.post("/verify", json={"claim": "fallback three"}).status_code == 429


def test_rate_limit_redis_down_fails_open(client, monkeypatch):
    _patch_happy_pipeline(monkeypatch)
    monkeypatch.setattr(main_module, "api_keys", set())
    monkeypatch.setattr(main_module, "rate_limit_per_min", 1)

    monkeypatch.setattr(main_module, "cache", None)
    assert client.post("/verify", json={"claim": "open claim one"}).status_code == 200
    assert client.post("/verify", json={"claim": "open claim two"}).status_code == 200

    broken_pipe = MagicMock()
    broken_pipe.execute.side_effect = RuntimeError("redis unavailable")
    broken_cache = MagicMock()
    broken_cache.pipeline.return_value = broken_pipe
    broken_cache.get.return_value = None
    broken_cache.setex.return_value = True
    monkeypatch.setattr(main_module, "cache", broken_cache)
    assert client.post("/verify", json={"claim": "open claim three"}).status_code == 200
    assert client.post("/verify", json={"claim": "open claim four"}).status_code == 200


def test_empty_and_whitespace_claim_returns_400(client):
    assert client.post("/verify", json={"claim": ""}).status_code == 400
    assert client.post("/verify", json={"claim": "   \n\t  "}).status_code == 400


def test_health_and_root_endpoints(client, fake_redis, monkeypatch):
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok", "redis": "ok", "models_ready": False}

    monkeypatch.setattr(main_module, "_models_loaded", True)
    assert client.get("/health").json() == {"status": "ok", "redis": "ok", "models_ready": True}

    monkeypatch.setattr(fake_redis, "ping", MagicMock(side_effect=RuntimeError("down")))
    assert client.get("/health").json() == {"status": "ok", "redis": "unavailable", "models_ready": True}

    monkeypatch.setattr(main_module, "cache", None)
    assert client.get("/health").json() == {"status": "ok", "redis": "unavailable", "models_ready": True}


def test_startup_preload_transitions_models_ready(monkeypatch):
    monkeypatch.setattr(main_module, "preload_models", lambda: None)
    main_module._run_model_preload()
    assert main_module._models_loaded is True
    assert main_module._preload_done.is_set()

    main_module._models_loaded = False
    main_module._preload_done.clear()
    monkeypatch.setattr(main_module, "preload_models", MagicMock(side_effect=RuntimeError("boom")))
    main_module._run_model_preload()
    assert main_module._models_loaded is False
    assert main_module._preload_done.is_set()


def test_cache_hit_miss_and_redis_errors(client, fake_redis, monkeypatch):
    key = main_module.normalize_cache_key("exercise helps heart")
    fake_redis.set(key, json.dumps({"verdict": "TRUE", "confidence": 0.9, "cached": False}))

    hit_resp = client.post("/verify", json={"claim": "Exercise helps heart!"})
    assert hit_resp.status_code == 200
    assert hit_resp.json()["cached"] is True
    assert hit_resp.json()["verdict"] == "TRUE"
    assert hit_resp.json()["meta"]["disclaimer"] == main_module.DISCLAIMER

    failing_pipe = MagicMock()
    failing_pipe.execute.side_effect = RuntimeError("redis rl down")
    failing_cache = MagicMock()
    failing_cache.get.side_effect = RuntimeError("redis read down")
    failing_cache.setex.side_effect = RuntimeError("redis write down")
    failing_cache.pipeline.return_value = failing_pipe
    monkeypatch.setattr(main_module, "cache", failing_cache)
    _patch_happy_pipeline(monkeypatch)

    resp = client.post("/verify", json={"claim": "exercise helps heart"})
    assert resp.status_code == 200
    assert resp.json()["verdict"] == "TRUE"
    assert resp.json()["meta"]["disclaimer"] == main_module.DISCLAIMER
    assert failing_cache.get.called
    assert failing_cache.setex.called


def test_determine_final_verdict_mixed_evidence(monkeypatch):
    monkeypatch.setenv("EVIDENCE_WEIGHTING", "0")
    verdict = {"verdict": "TRUE", "confidence": 0.95, "explanation": "Initial"}
    judge_result = {"papers": [{"stance": "SUPPORTS"}, {"stance": "CONTRADICTS"}]}
    out = main_module.determine_final_verdict(verdict, judge_result)
    assert out["verdict"] == "MISLEADING"
    assert out["confidence"] == 0.7
    assert "mixed" in out["explanation"].lower()

    low_verdict = {"verdict": "TRUE", "confidence": 0.4, "explanation": ""}
    low_conf = main_module.determine_final_verdict(low_verdict, judge_result)
    assert low_conf["confidence"] == 0.4

    imbalanced = {
        "papers": [
            {"study_type": "Meta-Analysis", "stance": "SUPPORTS", "quality_score": 5},
            {"study_type": "Case Reports", "stance": "CONTRADICTS", "quality_score": 3},
        ]
    }
    off_out = main_module.determine_final_verdict({"verdict": "TRUE", "confidence": 0.9, "explanation": ""}, imbalanced)
    assert off_out["verdict"] == "MISLEADING"

    monkeypatch.setenv("EVIDENCE_WEIGHTING", "1")
    monkeypatch.setenv("EVIDENCE_MIX_RATIO", "0.25")
    on_out = main_module.determine_final_verdict({"verdict": "TRUE", "confidence": 0.9, "explanation": ""}, imbalanced)
    assert on_out["verdict"] == "TRUE"
    assert on_out["confidence"] == 0.9

    comparable = {
        "papers": [
            {"study_type": "Meta-Analysis", "stance": "SUPPORTS", "quality_score": 5},
            {"study_type": "Randomized Controlled Trial", "stance": "CONTRADICTS", "quality_score": 4},
        ]
    }
    comp_out = main_module.determine_final_verdict(
        {"verdict": "TRUE", "confidence": 0.9, "explanation": ""},
        comparable,
    )
    assert comp_out["verdict"] == "MISLEADING"
    assert comp_out["confidence"] == 0.7
    assert "weight" in comp_out["explanation"].lower()

    empty_out = main_module.determine_final_verdict({"verdict": "TRUE", "confidence": 0.8, "explanation": ""}, {})
    assert empty_out["verdict"] == "TRUE"


def test_aggregate_sub_results_cases():
    single = [{"sub_claim": "c1", "verdict": "TRUE", "confidence": 0.8}]
    assert main_module.aggregate_sub_results(single) == ("TRUE", 0.8, "")

    assert main_module.aggregate_sub_results([
        {"sub_claim": "c1", "verdict": "TRUE", "confidence": 0.9},
        {"sub_claim": "c2", "verdict": "TRUE", "confidence": 0.8},
    ]) == ("TRUE", 0.8, "")

    assert main_module.aggregate_sub_results([
        {"sub_claim": "c1", "verdict": "FALSE", "confidence": 0.9},
        {"sub_claim": "c2", "verdict": "FALSE", "confidence": 0.85},
    ]) == ("FALSE", 0.85, "")

    assert main_module.aggregate_sub_results([
        {"sub_claim": "c1", "verdict": "TRUE", "confidence": 0.9},
        {"sub_claim": "c2", "verdict": "FALSE", "confidence": 0.85},
    ]) == ("MISLEADING", 0.85, "")

    assert main_module.aggregate_sub_results([
        {"sub_claim": "c1", "verdict": "INSUFFICIENT EVIDENCE", "confidence": 0.0},
        {"sub_claim": "c2", "verdict": "INSUFFICIENT EVIDENCE", "confidence": 0.0},
    ]) == ("INSUFFICIENT EVIDENCE", 0.0, "")

    verdict, conf, note = main_module.aggregate_sub_results([
        {"sub_claim": "c1", "verdict": "TRUE", "confidence": 0.8},
        {"sub_claim": "c2", "verdict": "INSUFFICIENT EVIDENCE", "confidence": 0.0},
    ])
    assert verdict == "TRUE"
    assert conf == 0.4
    assert "c2" in note

    assert main_module.aggregate_sub_results([
        {"sub_claim": "c1", "verdict": "ERROR", "confidence": 0.0},
        {"sub_claim": "c2", "verdict": "ERROR", "confidence": 0.0},
    ]) == ("ERROR", 0.0, "")


def test_verify_e2e_simple_compound_and_no_papers(client, fake_redis, monkeypatch):
    monkeypatch.setattr(
        main_module,
        "get_similar_papers",
        lambda claim, queries=None, timings=None: _sample_papers("101") if "smoke" in claim else _sample_papers("202"),
    )
    monkeypatch.setattr(main_module, "rewrite_query", lambda sc: {"queries": [sc], "model_used": "m-rw"})
    monkeypatch.setattr(
        main_module,
        "get_verdict",
        lambda claim, _p: {
            "verdict": "TRUE" if "smoke" in claim else "FALSE",
            "confidence": 0.9,
            "explanation": f"Exp for {claim}",
            "citations": [{"pmid": "101", "title": "Study"}],
            "model_used": "openai/gpt-oss-120b",
        },
    )
    monkeypatch.setattr(
        main_module,
        "judge_papers",
        lambda claim, papers: {
            "papers": [
                {
                    "pmid": papers[0]["pmid"],
                    "stance": "SUPPORTS",
                    "quality_score": 5,
                    "one_line_summary": "Sum",
                }
            ],
            "overall_quality": "HIGH",
            "quality_explanation": "Good",
            "model_used": "openai/gpt-oss-20b",
        },
    )
    monkeypatch.setattr(
        main_module,
        "explain_verdict",
        lambda **kw: {
            "plain_english": "Plain summary",
            "takeaway": "Takeaway",
            "evidence_strength": "Strong",
            "model_used": "openai/gpt-oss-120b",
        },
    )
    decompose_mock = MagicMock(
        return_value={
            "is_complex": True,
            "sub_claims": ["smoke harms lungs", "bleach cures flu"],
            "original_claim": "x",
            "model_used": "openai/gpt-oss-120b",
        }
    )
    monkeypatch.setattr(main_module, "decompose_claim", decompose_mock)

    simple = client.post("/verify", json={"claim": "smoke harms lungs"})
    assert simple.status_code == 200
    simple_data = simple.json()
    assert simple_data["verdict"] == "TRUE"
    assert len(simple_data["sub_results"]) == 1
    assert simple_data["meta"]["disclaimer"] == main_module.DISCLAIMER
    assert simple_data["meta"]["model_used"] == {
        "decomposer": None,
        "verdict": ["openai/gpt-oss-120b"],
        "judge": ["openai/gpt-oss-20b"],
        "explainer": "openai/gpt-oss-120b",
    }
    assert not decompose_mock.called
    cached_raw = fake_redis.get(main_module.normalize_cache_key("smoke harms lungs"))
    assert cached_raw is not None
    assert "disclaimer" not in json.loads(cached_raw).get("meta", {})

    compound_claim = "smoking cigarettes severely harms lungs and drinking bleach cures influenza"
    compound = client.post("/verify", json={"claim": compound_claim})
    assert compound.status_code == 200
    comp_data = compound.json()
    assert decompose_mock.call_count == 1
    assert comp_data["verdict"] == "MISLEADING"
    assert len(comp_data["sub_results"]) == 2
    assert comp_data["meta"]["disclaimer"] == main_module.DISCLAIMER
    assert comp_data["meta"]["model_used"]["decomposer"] == "openai/gpt-oss-120b"
    assert len(comp_data["meta"]["model_used"]["verdict"]) == 2
    assert "truncated_sub_claims" not in comp_data["meta"]

    monkeypatch.setattr(main_module, "get_similar_papers", lambda _c, queries=None, timings=None: [])
    no_papers = client.post("/verify", json={"claim": "obscure unsupported claim"})
    assert no_papers.status_code == 200
    np_data = no_papers.json()
    assert np_data["verdict"] == "INSUFFICIENT EVIDENCE"
    assert np_data["confidence"] == 0.0
    assert np_data["meta"]["disclaimer"] == main_module.DISCLAIMER
    assert fake_redis.get(main_module.normalize_cache_key("obscure unsupported claim")) is None


def test_decomposer_trigger_noun_phrase_and_truncation(client, monkeypatch):
    _patch_happy_pipeline(monkeypatch)
    decompose_mock = MagicMock()
    monkeypatch.setattr(main_module, "decompose_claim", decompose_mock)

    short_with_and = client.post("/verify", json={"claim": "salt and pepper cure colds"})
    assert short_with_and.status_code == 200
    assert len(short_with_and.json()["sub_results"]) == 1
    assert not decompose_mock.called

    noun_phrase_claim = "a diet high in salt and pepper significantly raises blood pressure"
    decompose_mock.return_value = {
        "is_complex": False,
        "sub_claims": [noun_phrase_claim],
        "original_claim": noun_phrase_claim,
        "model_used": "openai/gpt-oss-120b",
    }
    noun_resp = client.post("/verify", json={"claim": noun_phrase_claim})
    assert noun_resp.status_code == 200
    assert decompose_mock.call_count == 1
    assert len(noun_resp.json()["sub_results"]) == 1
    assert "truncated_sub_claims" not in noun_resp.json()["meta"]

    many_claim = "one two three four five six seven eight nine ten"
    decompose_mock.return_value = {
        "is_complex": True,
        "sub_claims": ["sub 1", "sub 2", "sub 3", "sub 4", "sub 5"],
        "original_claim": many_claim,
        "model_used": "openai/gpt-oss-120b",
    }
    trunc_resp = client.post("/verify", json={"claim": many_claim})
    assert trunc_resp.status_code == 200
    trunc_data = trunc_resp.json()
    assert len(trunc_data["sub_results"]) == 3
    assert trunc_data["meta"]["truncated_sub_claims"] == ["sub 4", "sub 5"]
    assert "sub 4" in trunc_data["explanation"]
    assert "sub 5" in trunc_data["explanation"]

    monkeypatch.setattr(main_module, "get_similar_papers", lambda _c, queries=None, timings=None: [])
    trunc_no_papers = client.post("/verify", json={"claim": many_claim + " extra"})
    assert trunc_no_papers.status_code == 200
    tnp_data = trunc_no_papers.json()
    assert tnp_data["verdict"] == "INSUFFICIENT EVIDENCE"
    assert tnp_data["meta"]["truncated_sub_claims"] == ["sub 4", "sub 5"]
    assert "sub 4" in tnp_data["explanation"]


def test_no_caching_when_partial_no_papers_or_error(client, fake_redis, monkeypatch):
    compound_claim = "daily aerobic exercise improves heart health and bleach cures influenza"
    monkeypatch.setattr(
        main_module,
        "decompose_claim",
        lambda claim: {
            "is_complex": True,
            "sub_claims": ["claim a", "claim b"],
            "original_claim": claim,
            "model_used": "m-dec",
        },
    )
    monkeypatch.setattr(
        main_module,
        "get_similar_papers",
        lambda c, queries=None, timings=None: _sample_papers("1") if c == "claim a" else [],
    )
    monkeypatch.setattr(main_module, "rewrite_query", lambda sc: {"queries": [sc], "model_used": "m-rw"})
    monkeypatch.setattr(
        main_module,
        "get_verdict",
        lambda _c, _p: {
            "verdict": "TRUE",
            "confidence": 0.9,
            "explanation": "Yes",
            "citations": [],
            "model_used": "m-ver",
        },
    )
    monkeypatch.setattr(
        main_module,
        "judge_papers",
        lambda _c, _p: {
            "papers": [{"pmid": "1", "stance": "SUPPORTS"}],
            "overall_quality": "HIGH",
            "quality_explanation": "Ok",
            "model_used": "m-jdg",
        },
    )
    monkeypatch.setattr(
        main_module,
        "explain_verdict",
        lambda **_kw: {
            "plain_english": "Plain",
            "takeaway": "Tip",
            "evidence_strength": "Moderate",
            "model_used": "m-exp",
        },
    )

    partial = client.post("/verify", json={"claim": compound_claim})
    assert partial.status_code == 200
    assert partial.json()["verdict"] == "TRUE"
    assert partial.json()["confidence"] == 0.45
    assert fake_redis.get(main_module.normalize_cache_key(compound_claim)) is None

    monkeypatch.setattr(main_module, "get_similar_papers", lambda _c, queries=None, timings=None: _sample_papers("1"))
    monkeypatch.setattr(
        main_module,
        "get_verdict",
        lambda c, _p: {
            "verdict": "ERROR" if c == "claim b" else "TRUE",
            "confidence": 0.0,
            "explanation": "Err",
            "citations": [],
            "model_used": "m-ver",
        },
    )
    err_resp = client.post("/verify", json={"claim": compound_claim})
    assert err_resp.status_code == 200
    assert fake_redis.get(main_module.normalize_cache_key(compound_claim)) is None


def test_feature_flags_off_and_on_in_verify(client, monkeypatch):
    _patch_happy_pipeline(monkeypatch)
    rewrite_mock = MagicMock(return_value={"queries": ["q1", "q2"], "model_used": "m-rw"})
    monkeypatch.setattr(main_module, "rewrite_query", rewrite_mock)
    captured = []

    def fake_retrieve(sc, queries=None, timings=None):
        captured.append((sc, queries))
        if timings is not None:
            timings.update({"esearch": 0.1, "efetch": 0.2, "embed": 0.3, "rerank": 0.4})
        paper = _sample_papers("777")[0]
        if main_module.flag_enabled("RERANK"):
            paper["rerank_score"] = 1.2345
        return [paper]

    monkeypatch.setattr(main_module, "get_similar_papers", fake_retrieve)

    monkeypatch.setenv("QUERY_REWRITE", "0")
    monkeypatch.setenv("RERANK", "0")
    off_resp = client.post("/verify", json={"claim": "exercise helps heart"})
    assert off_resp.status_code == 200
    off_data = off_resp.json()
    assert not rewrite_mock.called
    assert captured[-1] == ("exercise helps heart", None)
    assert "rewritten_queries" not in off_data["meta"]
    assert "rerank_score" not in off_data["papers"][0]
    expected_timing_keys = {
        "decompose",
        "rewrite",
        "esearch",
        "efetch",
        "embed",
        "rerank",
        "verdict_judge",
        "explain",
        "total",
    }
    assert expected_timing_keys == set(off_data["meta"]["timings"].keys())

    monkeypatch.setenv("QUERY_REWRITE", "1")
    monkeypatch.setenv("RERANK", "1")
    on_resp = client.post("/verify", json={"claim": "smoking harms lungs"})
    assert on_resp.status_code == 200
    on_data = on_resp.json()
    assert rewrite_mock.call_count == 1
    assert captured[-1] == ("smoking harms lungs", ["q1", "q2"])
    assert on_data["meta"]["rewritten_queries"] == [["q1", "q2"]]
    assert on_data["papers"][0]["rerank_score"] == 1.2345


def test_low_sim_cap_and_evidence_meta(client, monkeypatch):
    _patch_happy_pipeline(monkeypatch)
    low_paper = _sample_papers("300")[0]
    low_paper["similarity"] = 0.32
    monkeypatch.setattr(main_module, "get_similar_papers", lambda _c, queries=None, timings=None: [low_paper])
    monkeypatch.setattr(
        main_module,
        "judge_papers",
        lambda _c, _p: {
            "papers": [{"pmid": "300", "study_type": "Meta-Analysis", "stance": "SUPPORTS", "quality_score": 5}],
            "overall_quality": "HIGH",
            "quality_explanation": "Strong",
            "model_used": "m-jdg",
        },
    )

    monkeypatch.setenv("LOW_SIM_CAP", "0")
    monkeypatch.setenv("EVIDENCE_WEIGHTING", "0")
    resp_off = client.post("/verify", json={"claim": "low sim off claim"})
    assert resp_off.json()["confidence"] == 0.9
    assert "evidence" not in resp_off.json()["meta"]

    monkeypatch.setenv("LOW_SIM_CAP", "1")
    monkeypatch.setenv("LOW_SIM_THRESHOLD", "0.4")
    monkeypatch.setenv("EVIDENCE_WEIGHTING", "1")
    resp_on = client.post("/verify", json={"claim": "low sim on claim"})
    data_on = resp_on.json()
    assert data_on["confidence"] == 0.5
    assert "capped at 0.5" in data_on["explanation"]
    assert data_on["meta"]["evidence"][0]["support_weight"] == 1.0
    assert data_on["meta"]["evidence"][0]["tier_counts"]["High"] == 1


def test_calibration_abstention_and_missing_file(client, fake_redis, monkeypatch, tmp_path):
    _patch_happy_pipeline(monkeypatch)

    monkeypatch.setenv("CALIBRATION", "0")
    off_resp = client.post("/verify", json={"claim": "uncalibrated claim"})
    assert off_resp.json()["confidence"] == 0.9
    assert "calibrated" not in off_resp.json()["meta"]

    missing_path = str(tmp_path / "does_not_exist.json")
    monkeypatch.setattr(main_module, "CALIBRATION_PATH", missing_path)
    monkeypatch.setenv("CALIBRATION", "1")
    miss_resp = client.post("/verify", json={"claim": "missing cal claim"})
    assert miss_resp.json()["confidence"] == 0.9
    assert "calibrated" not in miss_resp.json()["meta"]

    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps({"xp": [0.0, 0.5, 1.0], "fp": [0.0, 0.25, 0.5]}), encoding="utf-8")
    monkeypatch.setattr(main_module, "CALIBRATION_PATH", str(cal_path))
    main_module._calibration_data = None
    main_module._calibration_attempted = False
    monkeypatch.setenv("ABSTAIN_THRESHOLD", "0.6")

    cal_resp = client.post("/verify", json={"claim": "calibrated abstain claim"})
    cal_data = cal_resp.json()
    assert cal_data["confidence"] == 0.45
    assert cal_data["meta"]["raw_confidence"] == 0.9
    assert cal_data["meta"]["calibrated"] is True
    assert cal_data["meta"]["abstained"] is True
    assert cal_data["meta"]["abstain_threshold"] == 0.6
    assert fake_redis.get(main_module.normalize_cache_key("calibrated abstain claim")) is None
