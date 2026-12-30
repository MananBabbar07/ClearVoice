import contextvars
import logging
import os
import re
import time
from contextlib import contextmanager
from typing import Optional

from groq import Groq

logger = logging.getLogger(__name__)
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

AGENT_MODEL_ENV: dict[str, str] = {
    "decomposer": "MODEL_DECOMPOSER",
    "rewriter": "MODEL_REWRITER",
    "verdict": "MODEL_VERDICT",
    "judge": "MODEL_JUDGE",
    "explainer": "MODEL_EXPLAINER",
}

_current_agent: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("current_agent", default=None)
_unavailable = set()

_DAILY_LIMIT_RE = re.compile(r"requests per day|\bRPD\b", re.IGNORECASE)
_TPM_LIMIT_RE = re.compile(r"tokens per minute|\bTPM\b", re.IGNORECASE)
_TRY_AGAIN_RE = re.compile(
    r"try again in\s+(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s|(\d+(?:\.\d+)?)\s*seconds)?",
    re.IGNORECASE,
)
_RETRY_AFTER_TEXT_RE = re.compile(r"retry[- ]after[:\s]+(\d+(?:\.\d+)?)", re.IGNORECASE)


@contextmanager
def use_agent(agent: Optional[str]):
    token = _current_agent.set(agent)
    try:
        yield
    finally:
        _current_agent.reset(token)


def resolve_models(agent: Optional[str] = None, default_models: Optional[list] = None) -> tuple[list, bool]:
    effective_agent = agent if agent is not None else _current_agent.get()
    if effective_agent in AGENT_MODEL_ENV:
        env_model = os.getenv(AGENT_MODEL_ENV[effective_agent], "").strip()
        if env_model:
            return [env_model], True
    pinned = os.getenv("PINNED_MODEL", "").strip()
    if pinned:
        return [pinned], True
    return list(default_models) if default_models is not None else list(MODELS), False


def _is_daily_limit(error_str: str) -> bool:
    return bool(_DAILY_LIMIT_RE.search(error_str or ""))


def _extract_retry_after_seconds(error: Exception, error_str: str) -> Optional[float]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        raw_header = headers.get("retry-after") or headers.get("Retry-After")
        if raw_header is not None:
            try:
                return float(raw_header)
            except (TypeError, ValueError):
                pass
    match = _TRY_AGAIN_RE.search(error_str or "")
    if match:
        mins = float(match.group(1)) if match.group(1) else 0.0
        secs = float(match.group(2) or match.group(3) or 0.0)
        if mins > 0 or secs > 0:
            return mins * 60.0 + secs
    header_match = _RETRY_AFTER_TEXT_RE.search(error_str or "")
    if header_match:
        return float(header_match.group(1))
    return None


def _is_per_minute_limit(error: Exception, error_str: str) -> tuple[bool, float]:
    if _is_daily_limit(error_str):
        return False, 0.0
    retry_after = _extract_retry_after_seconds(error, error_str)
    has_tpm = bool(_TPM_LIMIT_RE.search(error_str or ""))
    if has_tpm or (retry_after is not None and retry_after < 120.0):
        return True, (retry_after if retry_after is not None else 0.0)
    return False, 0.0


def _call_pinned_model(model: str, kwargs: dict, retries: int, validator=None):
    if model in _unavailable:
        return None, None
    tpm_retries = 0
    generic_attempts = 0
    while True:
        try:
            response = client.chat.completions.create(**kwargs)
            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            if validator is not None and not validator(raw):
                generic_attempts += 1
                logger.warning("[Validation] %s attempt %d failed validation", model, generic_attempts)
                if generic_attempts >= retries:
                    return None, None
                continue
            logger.info("[OK] Used model: %s", model)
            return raw, model
        except Exception as e:
            error_str = str(e)
            if "404" in error_str or "model_not_found" in error_str.lower():
                logger.warning("[ModelNotFound] %s unavailable: %s", model, e)
                _unavailable.add(model)
                return None, None
            if "401" in error_str or "invalid_api_key" in error_str.lower():
                logger.warning("[AuthError] %s auth error: %s", model, e)
                return None, None
            if _is_daily_limit(error_str):
                logger.warning("[DailyLimit] %s daily quota reached: %s", model, e)
                return None, None
            is_tpm, retry_after = _is_per_minute_limit(e, error_str)
            if is_tpm and tpm_retries < 3:
                wait_seconds = retry_after + 2.0
                logger.warning("[RateLimit] %s per-minute limit, sleeping %.1fs", model, wait_seconds)
                time.sleep(wait_seconds)
                tpm_retries += 1
                continue
            if "429" in error_str or "rate_limit" in error_str.lower() or is_tpm:
                logger.warning("[RateLimit] %s rate limit exhausted: %s", model, e)
                return None, None
            generic_attempts += 1
            logger.warning("[Error] %s attempt %d failed: %s", model, generic_attempts, e)
            if generic_attempts >= retries:
                return None, None
            time.sleep(2)


def call_groq(
    prompt: str,
    retries: int = 2,
    response_format: dict = None,
    models: list = None,
    validator=None,
    agent: Optional[str] = None,
):
    model_list, is_pinned = resolve_models(agent=agent, default_models=models)
    if is_pinned:
        model = model_list[0]
        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
        if response_format:
            kwargs["response_format"] = response_format
        return _call_pinned_model(model, kwargs, retries, validator=validator)

    for model in model_list:
        if model in _unavailable:
            continue
        for attempt in range(retries):
            try:
                kwargs = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                }
                if response_format:
                    kwargs["response_format"] = response_format

                response = client.chat.completions.create(**kwargs)
                raw = response.choices[0].message.content.strip()
                raw = raw.replace("```json", "").replace("```", "").strip()
                if validator is not None and not validator(raw):
                    logger.warning("[Validation] %s attempt %d failed validation", model, attempt + 1)
                    continue
                logger.info("[OK] Used model: %s", model)
                return raw, model
            except Exception as e:
                error_str = str(e)
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    logger.warning("[RateLimit] %s rate limited, trying next...", model)
                    break
                elif "401" in error_str:
                    logger.warning("[AuthError] %s auth error: %s", model, e)
                    break
                elif "404" in error_str or "model_not_found" in error_str.lower():
                    logger.warning("[ModelNotFound] %s unavailable: %s", model, e)
                    _unavailable.add(model)
                    break
                else:
                    logger.warning("[Error] %s attempt %d failed: %s", model, attempt + 1, e)
                    time.sleep(2)

    return None, None
