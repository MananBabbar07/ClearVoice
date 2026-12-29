import json

import verify
from agents import decomposer, explainer, judge, query_rewriter


def test_judge_papers_positional_injection_and_validation(mock_call_groq):
    papers = [
        {
            "pmid": "111",
            "title": "Paper A",
            "journal": "J1",
            "year": 2022,
            "abstract": "Text A",
            "study_type": "Meta-Analysis",
        },
        {
            "pmid": "222",
            "title": "Paper B",
            "journal": "J2",
            "year": 2021,
            "abstract": "Text B",
            "study_type": "Review",
        },
    ]
    payload = {
        "papers": [
            {"paper_number": 9, "stance": "SUPPORTS", "quality_score": 5, "one_line_summary": "Supports"},
            {"paper_number": 7, "stance": "contradicts", "quality_score": 4, "one_line_summary": "Contradicts"},
        ],
        "overall_quality": "HIGH",
        "quality_explanation": "Solid evidence.",
    }
    mock_call_groq.return_value = (json.dumps(payload), "openai/gpt-oss-20b")

    result = judge.judge_papers("exercise helps health", papers)
    assert result["model_used"] == "openai/gpt-oss-20b"
    assert len(result["papers"]) == 2
    assert result["papers"][0]["paper_number"] == 1
    assert result["papers"][0]["pmid"] == "111"
    assert result["papers"][0]["study_type"] == "Meta-Analysis"
    assert result["papers"][1]["paper_number"] == 2
    assert result["papers"][1]["pmid"] == "222"
    assert result["papers"][1]["study_type"] == "Review"
    assert result["papers"][1]["stance"] == "CONTRADICTS"

    validator = mock_call_groq.call_args.kwargs["validator"]
    assert validator(json.dumps(payload)) is True
    assert validator(json.dumps({"papers": [payload["papers"][0]]})) is False
    assert validator(json.dumps({"papers": [{"stance": "INVALID"}, {"stance": "SUPPORTS"}]})) is False
    assert validator("not json") is False


def test_judge_papers_malformed_json_fallback(mock_call_groq):
    papers = [{"pmid": "111", "title": "P", "journal": "J", "year": 2020, "abstract": "Abs", "study_type": "Other"}]
    mock_call_groq.return_value = ("not valid json at all", "openai/gpt-oss-120b")

    result = judge.judge_papers("claim", papers)
    assert result["papers"] == []
    assert result["overall_quality"] == "UNKNOWN"
    assert result["model_used"] == "openai/gpt-oss-120b"


def test_verify_and_agents_extract_json_and_fallbacks(mock_call_groq):
    verdict_json = '{"verdict": "TRUE", "confidence": 0.9, "explanation": "Yes", "citations": []}'
    mock_call_groq.return_value = (f"prefix {verdict_json} suffix", "m1")
    sample = [{"pmid": "1", "title": "T", "journal": "J", "year": 2023, "abstract": "A", "similarity": 0.8}]
    res = verify.get_verdict("claim", sample)
    assert res["verdict"] == "TRUE"
    assert res["model_used"] == "m1"

    mock_call_groq.return_value = (None, None)
    err = verify.get_verdict("claim", [])
    assert err["verdict"] == "ERROR"

    mock_call_groq.return_value = (
        '{"is_complex": true, "sub_claims": ["a", "b"], "original_claim": "a and b"}',
        "m-dec",
    )
    dec_ok = decomposer.decompose_claim("a and b")
    assert dec_ok["is_complex"] is True
    assert dec_ok["model_used"] == "m-dec"
    sent_prompt = mock_call_groq.call_args.args[0]
    assert "salt and pepper" in sent_prompt
    assert "independent assertions" in sent_prompt

    mock_call_groq.return_value = (
        '{"is_complex": false, "sub_claims": ["salt", "pepper"], "original_claim": "salt and pepper help"}',
        "m-dec",
    )
    dec_simple = decomposer.decompose_claim("salt and pepper help")
    assert dec_simple["is_complex"] is False
    assert dec_simple["sub_claims"] == ["salt and pepper help"]

    mock_call_groq.return_value = ("not json", None)
    dec_fallback = decomposer.decompose_claim("simple claim")
    assert dec_fallback["is_complex"] is False
    assert dec_fallback["sub_claims"] == ["simple claim"]

    mock_call_groq.return_value = (
        'wrap {"plain_english": "Clear.", "takeaway": "Tip.", "evidence_strength": "Strong"} end',
        "m-exp",
    )
    exp_ok = explainer.explain_verdict("claim", "TRUE", 0.9, "Tech exp", {})
    assert exp_ok["plain_english"] == "Clear."
    assert exp_ok["model_used"] == "m-exp"

    mock_call_groq.return_value = ("bad", None)
    exp_fallback = explainer.explain_verdict("claim", "TRUE", 0.9, "Tech exp", {})
    assert exp_fallback["plain_english"] == "Tech exp"


def test_query_rewriter_success_validation_and_fallbacks(mock_call_groq):
    mock_call_groq.return_value = (
        json.dumps({"queries": [r'(\"vitamin D\" OR cholecalciferol) AND colds', "vitamin D colds"]}),
        "openai/gpt-oss-120b",
    )
    ok = query_rewriter.rewrite_query("vitamin C prevents colds")
    assert ok["queries"] == ['("vitamin D" OR cholecalciferol) AND colds', "vitamin D colds"]
    assert ok["model_used"] == "openai/gpt-oss-120b"
    prompt = mock_call_groq.call_args.args[0]
    assert "parentheses around every OR group" in prompt
    assert "MeSH tags" in prompt

    validator = mock_call_groq.call_args.kwargs["validator"]
    assert validator(json.dumps({"queries": ["(a OR b) AND c", "a c"]})) is True
    assert validator(json.dumps({"queries": [r'\"term a\" AND term b']})) is True
    assert validator(json.dumps({"queries": []})) is False
    assert validator(json.dumps({"queries": ["a", "b", "c"]})) is False
    assert validator(json.dumps({"queries": ["(a OR b"]})) is False
    assert validator(json.dumps({"queries": ["a) OR (b"]})) is False
    assert validator(json.dumps({"queries": ['"unclosed quote']})) is False
    assert validator(json.dumps({"queries": ["  "]})) is False
    assert validator("not json") is False

    mock_call_groq.return_value = (
        json.dumps({"queries": ["q1", "q2", "q3"]}),
        "openai/gpt-oss-120b",
    )
    capped = query_rewriter.rewrite_query("cap claim")
    assert capped["queries"] == ["q1", "q2"]

    mock_call_groq.return_value = ("malformed", "openai/gpt-oss-20b")
    malformed = query_rewriter.rewrite_query("original sub claim")
    assert malformed["queries"] == ["original sub claim"]

    mock_call_groq.side_effect = RuntimeError("groq failure")
    failed = query_rewriter.rewrite_query("fallback sub claim")
    assert failed["queries"] == ["fallback sub claim"]
    assert failed["model_used"] is None


def test_judge_models_env_override(monkeypatch):
    monkeypatch.delenv("JUDGE_MODELS", raising=False)
    assert judge.get_judge_models() == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

    monkeypatch.setenv("JUDGE_MODELS", " alt-model-1 , alt-model-2 , ")
    assert judge.get_judge_models() == ["alt-model-1", "alt-model-2"]
