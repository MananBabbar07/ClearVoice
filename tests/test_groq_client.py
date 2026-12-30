from unittest.mock import MagicMock

import groq_client
import pytest


def _make_completion(text: str):
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


@pytest.fixture
def mock_groq_create(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(groq_client, "client", fake)
    return fake.chat.completions.create


def test_call_groq_fallback_order(monkeypatch, mock_groq_create):
    monkeypatch.setattr(groq_client.time, "sleep", lambda *_: None)
    mock_groq_create.side_effect = [
        RuntimeError("temporary error"),
        RuntimeError("temporary error"),
        _make_completion('{"ok": true}'),
    ]

    raw, model = groq_client.call_groq("prompt", retries=2, models=["model-a", "model-b"])
    assert raw == '{"ok": true}'
    assert model == "model-b"
    called_models = [call.kwargs["model"] for call in mock_groq_create.call_args_list]
    assert called_models == ["model-a", "model-a", "model-b"]


def test_call_groq_429_moves_to_next_model(mock_groq_create):
    mock_groq_create.side_effect = [
        RuntimeError("Error 429 rate_limit exceeded"),
        _make_completion("ok"),
    ]

    raw, model = groq_client.call_groq("prompt", retries=3, models=["m1", "m2"])
    assert (raw, model) == ("ok", "m2")
    assert mock_groq_create.call_count == 2


def test_call_groq_401_moves_to_next_model(mock_groq_create):
    mock_groq_create.side_effect = [
        RuntimeError("Error code: 401 unauthorized"),
        _make_completion("ok"),
    ]

    raw, model = groq_client.call_groq("prompt", retries=3, models=["m1", "m2"])
    assert (raw, model) == ("ok", "m2")
    assert mock_groq_create.call_count == 2


def test_call_groq_404_marks_unavailable_and_skips_future_calls(mock_groq_create):
    mock_groq_create.side_effect = [
        RuntimeError("Error code: 404 model_not_found"),
        _make_completion("from m2"),
        _make_completion("from m2 again"),
    ]

    raw1, model1 = groq_client.call_groq("p1", models=["missing-model", "m2"])
    assert (raw1, model1) == ("from m2", "m2")
    assert "missing-model" in groq_client._unavailable

    raw2, model2 = groq_client.call_groq("p2", models=["missing-model", "m2"])
    assert (raw2, model2) == ("from m2 again", "m2")
    called_models = [call.kwargs["model"] for call in mock_groq_create.call_args_list]
    assert called_models == ["missing-model", "m2", "m2"]


def test_call_groq_returns_none_when_all_models_unavailable(mock_groq_create):
    groq_client._unavailable.update(["m1", "m2"])

    raw, model = groq_client.call_groq("prompt", models=["m1", "m2"])
    assert (raw, model) == (None, None)
    assert mock_groq_create.call_count == 0


def test_call_groq_validator_rejection_moves_on(mock_groq_create):
    mock_groq_create.side_effect = [
        _make_completion("invalid"),
        _make_completion("invalid"),
        _make_completion("valid"),
    ]

    raw, model = groq_client.call_groq(
        "prompt",
        retries=2,
        models=["m1", "m2"],
        validator=lambda r: r == "valid",
    )
    assert (raw, model) == ("valid", "m2")


def test_call_groq_all_fail_returns_none(monkeypatch, mock_groq_create):
    monkeypatch.setattr(groq_client.time, "sleep", lambda *_: None)
    mock_groq_create.side_effect = RuntimeError("boom")

    raw, model = groq_client.call_groq("prompt", retries=2, models=["m1", "m2"])
    assert (raw, model) == (None, None)


def test_per_agent_model_env_and_pinned_model_precedence(monkeypatch, mock_groq_create):
    for env_var in (
        "PINNED_MODEL",
        "MODEL_DECOMPOSER",
        "MODEL_REWRITER",
        "MODEL_VERDICT",
        "MODEL_JUDGE",
        "MODEL_EXPLAINER",
    ):
        monkeypatch.delenv(env_var, raising=False)

    assert groq_client.resolve_models("decomposer") == (groq_client.MODELS, False)
    assert groq_client.resolve_models("judge", ["j1", "j2"]) == (["j1", "j2"], False)

    monkeypatch.setenv("PINNED_MODEL", "global-model")
    for agent_name in ("decomposer", "rewriter", "verdict", "judge", "explainer"):
        assert groq_client.resolve_models(agent_name) == (["global-model"], True)

    monkeypatch.setenv("MODEL_DECOMPOSER", "dec-m")
    monkeypatch.setenv("MODEL_REWRITER", "rew-m")
    monkeypatch.setenv("MODEL_VERDICT", "ver-m")
    monkeypatch.setenv("MODEL_JUDGE", "jdg-m")
    monkeypatch.setenv("MODEL_EXPLAINER", "exp-m")

    mock_groq_create.return_value = _make_completion("ok")
    for agent_name, expected in [
        ("decomposer", "dec-m"),
        ("rewriter", "rew-m"),
        ("verdict", "ver-m"),
        ("judge", "jdg-m"),
        ("explainer", "exp-m"),
    ]:
        if agent_name == "verdict":
            with groq_client.use_agent("verdict"):
                raw, used = groq_client.call_groq("prompt", models=["fallback-other"])
        else:
            raw, used = groq_client.call_groq("prompt", models=["fallback-other"], agent=agent_name)
        assert (raw, used) == ("ok", expected)

    assert [c.kwargs["model"] for c in mock_groq_create.call_args_list] == [
        "dec-m",
        "rew-m",
        "ver-m",
        "jdg-m",
        "exp-m",
    ]


def test_pinned_mode_per_minute_retries_same_model(monkeypatch, mock_groq_create):
    monkeypatch.setenv("MODEL_JUDGE", "pinned-j")
    sleeps = []
    monkeypatch.setattr(groq_client.time, "sleep", lambda s: sleeps.append(s))

    mock_groq_create.side_effect = [
        RuntimeError("Error 429 tokens per minute (TPM): Please try again in 5s"),
        RuntimeError("Error 429 rate_limit: Please try again in 3.5 seconds"),
        _make_completion("recovered"),
    ]
    raw, model = groq_client.call_groq("prompt", agent="judge")
    assert (raw, model) == ("recovered", "pinned-j")
    assert [c.kwargs["model"] for c in mock_groq_create.call_args_list] == ["pinned-j"] * 3
    assert sleeps == [7.0, 5.5]

    sleeps.clear()
    mock_groq_create.reset_mock()
    mock_groq_create.side_effect = RuntimeError("Error 429 TPM: Please try again in 1s")
    raw2, model2 = groq_client.call_groq("prompt", agent="judge")
    assert (raw2, model2) == (None, None)
    assert mock_groq_create.call_count == 4
    assert sleeps == [3.0, 3.0, 3.0]


def test_pinned_mode_daily_limit_auth_and_404_stop_immediately(monkeypatch, mock_groq_create):
    monkeypatch.setenv("PINNED_MODEL", "only-model")
    sleeps = []
    monkeypatch.setattr(groq_client.time, "sleep", lambda s: sleeps.append(s))

    mock_groq_create.side_effect = RuntimeError("Error 429 requests per day (RPD): Limit 100")
    assert groq_client.call_groq("p1", agent="decomposer") == (None, None)
    assert mock_groq_create.call_count == 1
    assert sleeps == []

    mock_groq_create.reset_mock()
    mock_groq_create.side_effect = RuntimeError("Error 401 unauthorized invalid_api_key")
    assert groq_client.call_groq("p2", agent="explainer") == (None, None)
    assert mock_groq_create.call_count == 1
    assert sleeps == []

    mock_groq_create.reset_mock()
    mock_groq_create.side_effect = RuntimeError("Error 404 model_not_found")
    assert groq_client.call_groq("p3", agent="rewriter") == (None, None)
    assert "only-model" in groq_client._unavailable
    assert mock_groq_create.call_count == 1
    assert groq_client.call_groq("p4", agent="rewriter") == (None, None)
    assert mock_groq_create.call_count == 1
