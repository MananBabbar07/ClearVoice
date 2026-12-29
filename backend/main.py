import hashlib
import json
import logging
import os
import re
import secrets
import string
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))

import numpy as np
import redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv(override=True)

from agents.decomposer import decompose_claim
from agents.explainer import explain_verdict
from agents.judge import judge_papers
from agents.query_rewriter import rewrite_query
from evidence import compute_evidence
from retrieval import get_similar_papers, preload_models
from verify import get_verdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DISCLAIMER = "Not medical advice. Research tool only."
CACHE_TTL = 60 * 60 * 24
CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")

_preload_lock = threading.Lock()
_preload_started = False
_preload_done = threading.Event()
_models_loaded = False

_calibration_lock = threading.Lock()
_calibration_data = None
_calibration_attempted = False


def flag_enabled(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


def parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def parse_optional_float_env(name: str) -> Optional[float]:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def parse_allowed_origins(raw: str, env: str) -> list:
    origins = [origin.strip() for origin in (raw or "").split(",") if origin.strip()]
    if origins:
        return origins
    if (env or "").strip().lower() == "dev":
        return ["http://localhost:5173"]
    logger.warning("[CORS] ALLOWED_ORIGINS not set; allowing no cross-origin requests.")
    return []


def parse_api_keys(raw: str) -> set:
    return {key.strip() for key in (raw or "").split(",") if key.strip()}


def parse_rate_limit(raw: str, default: int = 10) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


app = FastAPI(title="ClearVoice API", version="2.0.0")

allowed_origins = parse_allowed_origins(os.getenv("ALLOWED_ORIGINS", ""), os.getenv("ENV", ""))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_keys = parse_api_keys(os.getenv("API_KEYS", ""))
if not api_keys:
    logger.warning("[ClientKey] API_KEYS not set, running in open dev mode.")

rate_limit_per_min = parse_rate_limit(os.getenv("RATE_LIMIT_PER_MIN", "10"))


def _run_model_preload() -> None:
    global _models_loaded
    try:
        preload_models()
        _models_loaded = True
    except Exception as e:
        logger.warning("[Preload] Failed to preload models: %s", e)
    finally:
        _preload_done.set()


def start_model_preload() -> None:
    global _preload_started
    with _preload_lock:
        if _preload_started:
            return
        _preload_started = True
        _preload_done.clear()
        thread = threading.Thread(target=_run_model_preload, daemon=True)
        thread.start()


@app.on_event("startup")
def on_startup() -> None:
    start_model_preload()


def _get_calibration() -> Optional[dict]:
    global _calibration_data, _calibration_attempted
    with _calibration_lock:
        if _calibration_attempted:
            return _calibration_data
        _calibration_attempted = True
        if not os.path.exists(CALIBRATION_PATH):
            logger.warning("[Calibration] %s not found, skipping calibration.", CALIBRATION_PATH)
            return None
        try:
            with open(CALIBRATION_PATH, encoding="utf-8") as f:
                data = json.load(f)
            xp = data.get("xp")
            fp = data.get("fp")
            if (
                not isinstance(xp, list)
                or not isinstance(fp, list)
                or len(xp) == 0
                or len(xp) != len(fp)
            ):
                raise ValueError("Invalid calibration knots")
            xp_f = [float(x) for x in xp]
            fp_f = [float(y) for y in fp]
            _calibration_data = {"xp": xp_f, "fp": fp_f}
            return _calibration_data
        except Exception as e:
            logger.warning("[Calibration] Failed to load %s: %s", CALIBRATION_PATH, e)
            return None


def apply_calibration(confidence: float) -> tuple:
    if not flag_enabled("CALIBRATION", default="0"):
        return confidence, None
    cal = _get_calibration()
    if cal is None:
        return confidence, None
    calibrated = round(float(np.interp(float(confidence), cal["xp"], cal["fp"])), 4)
    return calibrated, round(float(confidence), 4)


def init_redis_cache():
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        logger.warning("[Redis] REDIS_URL not set, running without cache.")
        return None
    try:
        return redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
    except Exception as e:
        logger.warning("[Redis] Failed to initialize client, running without cache: %s", e)
        return None


cache = init_redis_cache()


class ClaimRequest(BaseModel):
    claim: str


def authenticate_request(raw_key: Optional[str]) -> Optional[str]:
    provided = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None
    if not api_keys:
        return provided
    if not provided or not any(secrets.compare_digest(provided, valid_key) for valid_key in api_keys):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return provided


def attach_disclaimer(payload: dict) -> dict:
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    meta["disclaimer"] = DISCLAIMER
    payload["meta"] = meta
    return payload


def enforce_rate_limit(http_request: Request, api_key: Optional[str]) -> None:
    if cache is None:
        logger.warning("[RateLimit] Redis unavailable, failing open.")
        return
    if api_key:
        digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
        identifier = f"key:{digest}"
    else:
        forwarded_for = http_request.headers.get("X-Forwarded-For", "")
        first_ip = forwarded_for.split(",")[0].strip() if forwarded_for else ""
        client_host = first_ip or (http_request.client.host if http_request.client else "unknown")
        identifier = f"ip:{client_host}"
    now = int(time.time())
    window = now // 60
    retry_after = max(1, 60 - (now % 60))
    rl_key = f"rl:{identifier}:{window}"
    try:
        pipe = cache.pipeline(transaction=True)
        pipe.set(rl_key, 0, ex=60, nx=True)
        pipe.incr(rl_key)
        _, count = pipe.execute()
    except Exception as e:
        logger.warning("[RateLimit] Redis error, failing open: %s", e)
        return
    if count > rate_limit_per_min:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )


def normalize_cache_key(claim: str) -> str:
    collapsed = re.sub(r"\s+", " ", claim.strip().lower())
    stripped = collapsed.rstrip(string.punctuation).strip()
    return f"v2:{stripped}"


def safe_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_papers(papers: list) -> list:
    formatted = []
    for p in papers:
        entry = {
            "pmid": p["pmid"],
            "title": p["title"],
            "journal": p["journal"],
            "year": p["year"],
            "similarity": round(float(p["similarity"]), 2),
            "study_type": p.get("study_type", "Other"),
            "publication_types": p.get("publication_types", []),
        }
        if "rerank_score" in p:
            entry["rerank_score"] = round(float(p["rerank_score"]), 4)
        formatted.append(entry)
    return formatted


def determine_final_verdict(verdict: dict, judge_result: dict) -> dict:
    papers = judge_result.get("papers") or []
    if flag_enabled("EVIDENCE_WEIGHTING", default="0"):
        ev = compute_evidence(papers)
        support_w = ev["support_weight"]
        contradict_w = ev["contradict_weight"]
        low_w = min(support_w, contradict_w)
        high_w = max(support_w, contradict_w)
        ratio = parse_float_env("EVIDENCE_MIX_RATIO", 0.25)
        if high_w > 0 and low_w >= ratio * high_w:
            verdict["verdict"] = "MISLEADING"
            conf_val = safe_float(verdict.get("confidence"), 0.5)
            verdict["confidence"] = min(conf_val, 0.7)
            verdict["explanation"] = (
                verdict.get("explanation", "")
                + f" Note: Evidence is mixed — support weight {support_w:.2f} vs "
                + f"contradict weight {contradict_w:.2f}."
            )
        return verdict

    supports = sum(1 for p in papers if isinstance(p, dict) and p.get("stance") == "SUPPORTS")
    contradicts = sum(1 for p in papers if isinstance(p, dict) and p.get("stance") == "CONTRADICTS")

    if supports > 0 and contradicts > 0:
        verdict["verdict"] = "MISLEADING"
        conf_val = safe_float(verdict.get("confidence"), 0.5)
        verdict["confidence"] = min(conf_val, 0.7)
        verdict["explanation"] = (
            verdict.get("explanation", "")
            + f" Note: Evidence is mixed — {supports} paper(s) support and "
            + f"{contradicts} paper(s) contradict this claim."
        )

    return verdict


def aggregate_sub_results(sub_results: list) -> tuple:
    if len(sub_results) == 1:
        return sub_results[0]["verdict"], sub_results[0]["confidence"], ""

    evidenced = [sr for sr in sub_results if sr["verdict"] != "INSUFFICIENT EVIDENCE"]
    if not evidenced:
        return "INSUFFICIENT EVIDENCE", 0.0, ""

    evidenced_verdicts = [sr["verdict"] for sr in evidenced]
    unverified_claims = [sr["sub_claim"] for sr in sub_results if sr["verdict"] == "INSUFFICIENT EVIDENCE"]

    if all(v == "TRUE" for v in evidenced_verdicts):
        overall_verdict = "TRUE"
    elif all(v == "FALSE" for v in evidenced_verdicts):
        overall_verdict = "FALSE"
    elif all(v == "ERROR" for v in evidenced_verdicts):
        return "ERROR", 0.0, ""
    else:
        overall_verdict = "MISLEADING"

    if unverified_claims:
        evidenced_min_conf = min(sr["confidence"] for sr in evidenced)
        overall_confidence = round(evidenced_min_conf * 0.5, 2)
        note = " Note: Insufficient evidence found for sub-claim(s): " + "; ".join(unverified_claims) + "."
    else:
        overall_confidence = min(sr["confidence"] for sr in sub_results)
        note = ""

    return overall_verdict, overall_confidence, note


@app.get("/")
def root():
    return {"status": "ClearVoice API is running", "version": "2.0.0"}


@app.get("/health")
def health():
    if cache is None:
        redis_status = "unavailable"
    else:
        try:
            cache.ping()
            redis_status = "ok"
        except Exception:
            redis_status = "unavailable"
    return {"status": "ok", "redis": redis_status, "models_ready": _models_loaded}


@app.post("/verify")
def verify_claim(request: ClaimRequest, http_request: Request):
    authenticated_key = authenticate_request(http_request.headers.get("X-API-Key"))
    enforce_rate_limit(http_request, authenticated_key)

    claim = request.claim.strip()

    if not claim:
        raise HTTPException(status_code=400, detail="Claim cannot be empty")

    if _preload_started and not _preload_done.is_set():
        _preload_done.wait(timeout=120.0)

    cache_key = normalize_cache_key(claim)

    if cache is not None:
        try:
            cached = cache.get(cache_key)
            if cached:
                result = json.loads(cached)
                result["cached"] = True
                return attach_disclaimer(result)
        except Exception as e:
            logger.warning("[Redis] Cache read failed, skipping cache: %s", e)

    req_start = time.perf_counter()
    timings = {
        "decompose": 0.0,
        "rewrite": 0.0,
        "esearch": 0.0,
        "efetch": 0.0,
        "embed": 0.0,
        "rerank": 0.0,
        "verdict_judge": 0.0,
        "explain": 0.0,
        "total": 0.0,
    }

    t0 = time.perf_counter()
    if len(claim.split()) > 8:
        decomposition = dict(decompose_claim(claim))
    else:
        decomposition = {
            "is_complex": False,
            "sub_claims": [claim],
            "original_claim": claim,
            "model_used": None,
        }
    timings["decompose"] = round(time.perf_counter() - t0, 4)

    decomposer_model = decomposition.pop("model_used", None)
    raw_sub_claims = [
        sc.strip() for sc in (decomposition.get("sub_claims") or [claim]) if isinstance(sc, str) and sc.strip()
    ]
    if not raw_sub_claims:
        raw_sub_claims = [claim]
    truncated_sub_claims = raw_sub_claims[3:]
    sub_claims = raw_sub_claims[:3]
    decomposition["sub_claims"] = sub_claims
    truncation_note = ""
    if truncated_sub_claims:
        skipped = "; ".join(truncated_sub_claims)
        truncation_note = (
            f" Note: Claim produced {len(raw_sub_claims)} sub-claims; evaluated first 3 and skipped: {skipped}."
        )

    use_query_rewrite = flag_enabled("QUERY_REWRITE")

    def _retrieve_for_subclaim(sc: str):
        sc_timings = {"rewrite": 0.0, "esearch": 0.0, "efetch": 0.0, "embed": 0.0, "rerank": 0.0}
        if use_query_rewrite:
            t_rw = time.perf_counter()
            rewritten = rewrite_query(sc).get("queries") or [sc]
            sc_timings["rewrite"] = round(time.perf_counter() - t_rw, 4)
            papers = get_similar_papers(sc, queries=rewritten, timings=sc_timings)
            return rewritten, papers, sc_timings
        papers = get_similar_papers(sc, timings=sc_timings)
        return None, papers, sc_timings

    with ThreadPoolExecutor(max_workers=3) as retrieval_executor:
        retrieval_results = list(retrieval_executor.map(_retrieve_for_subclaim, sub_claims))

    rewritten_queries = [item[0] for item in retrieval_results]
    papers_by_idx = [item[1] for item in retrieval_results]
    for _, _, sc_timings in retrieval_results:
        for stage in ("rewrite", "esearch", "efetch", "embed", "rerank"):
            timings[stage] = round(timings[stage] + float(sc_timings.get(stage, 0.0)), 4)

    t_vj = time.perf_counter()
    verdict_futures = {}
    judge_futures = {}
    with ThreadPoolExecutor(max_workers=3) as llm_executor:
        for idx, (sc, sc_papers) in enumerate(zip(sub_claims, papers_by_idx)):
            if sc_papers:
                verdict_futures[idx] = llm_executor.submit(get_verdict, sc, sc_papers)
                judge_futures[idx] = llm_executor.submit(judge_papers, sc, sc_papers)

        verdict_raw_by_idx = {idx: fut.result() for idx, fut in verdict_futures.items()}
        judge_raw_by_idx = {idx: fut.result() for idx, fut in judge_futures.items()}
    timings["verdict_judge"] = round(time.perf_counter() - t_vj, 4)

    use_low_sim_cap = flag_enabled("LOW_SIM_CAP", default="0")
    low_sim_threshold = parse_float_env("LOW_SIM_THRESHOLD", 0.4)
    use_evidence_weighting = flag_enabled("EVIDENCE_WEIGHTING", default="0")

    sub_results = []
    sub_verdicts_full = []
    sub_judges_full = []
    verdict_models = []
    judge_models = []
    evidence_meta = []

    for idx, sc in enumerate(sub_claims):
        sc_papers = papers_by_idx[idx]
        if not sc_papers:
            sc_verdict = {
                "verdict": "INSUFFICIENT EVIDENCE",
                "confidence": 0.0,
                "explanation": "No relevant peer-reviewed studies found for this claim.",
                "citations": [],
            }
            sc_judge = {}
            verdict_model = None
            judge_model = None
            ev_summary = compute_evidence([])
        else:
            sc_verdict = determine_final_verdict(verdict_raw_by_idx[idx], judge_raw_by_idx[idx])
            sc_judge = judge_raw_by_idx[idx]
            verdict_model = sc_verdict.pop("model_used", None)
            judge_model = sc_judge.pop("model_used", None)
            ev_summary = compute_evidence(sc_judge.get("papers") or [])
            if use_low_sim_cap:
                best_sim = max(safe_float(p.get("similarity"), 0.0) for p in sc_papers)
                if best_sim < low_sim_threshold:
                    sc_verdict["confidence"] = min(safe_float(sc_verdict.get("confidence"), 0.0), 0.5)
                    sc_verdict["explanation"] = (
                        sc_verdict.get("explanation", "")
                        + f" Note: Top study similarity ({best_sim:.2f}) is below "
                        + f"{low_sim_threshold:.2f}; confidence capped at 0.5."
                    )

        formatted_papers = format_papers(sc_papers)
        sub_verdicts_full.append(sc_verdict)
        sub_judges_full.append(sc_judge)
        verdict_models.append(verdict_model)
        judge_models.append(judge_model)
        evidence_meta.append({
            "support_weight": ev_summary["support_weight"],
            "contradict_weight": ev_summary["contradict_weight"],
            "net_score": ev_summary["net_score"],
            "tier_counts": ev_summary["tier_counts"],
        })
        sub_results.append({
            "sub_claim": sc,
            "verdict": sc_verdict.get("verdict", "ERROR"),
            "confidence": safe_float(sc_verdict.get("confidence"), 0.0),
            "papers": formatted_papers,
        })

    if all(not p for p in papers_by_idx):
        timings["total"] = round(time.perf_counter() - req_start, 4)
        meta = {
            "timings": timings,
            "model_used": {
                "decomposer": decomposer_model,
                "verdict": verdict_models,
                "judge": judge_models,
                "explainer": None,
            },
        }
        if use_query_rewrite:
            meta["rewritten_queries"] = rewritten_queries
        if use_evidence_weighting:
            meta["evidence"] = evidence_meta
        if truncated_sub_claims:
            meta["truncated_sub_claims"] = truncated_sub_claims
        return attach_disclaimer({
            "verdict": "INSUFFICIENT EVIDENCE",
            "confidence": 0.0,
            "explanation": "No relevant peer-reviewed studies found for this claim." + truncation_note,
            "citations": [],
            "papers": [],
            "judge": {},
            "decomposition": decomposition,
            "sub_results": sub_results,
            "plain_english": "We couldn't find any relevant medical studies to evaluate this claim.",
            "takeaway": "Consult a medical professional for guidance.",
            "evidence_strength": "Insufficient",
            "cached": False,
            "meta": meta,
        })

    overall_verdict, overall_confidence, unverified_note = aggregate_sub_results(sub_results)

    primary_idx = next((i for i, p in enumerate(papers_by_idx) if p), 0)
    primary_verdict = dict(sub_verdicts_full[primary_idx])
    primary_judge = sub_judges_full[primary_idx]
    primary_papers = sub_results[primary_idx]["papers"]

    if len(sub_results) > 1:
        combined_explanation = " | ".join(
            f"{sr['sub_claim']} -> {sr['verdict']}: {sub_verdicts_full[i].get('explanation', '')}"
            for i, sr in enumerate(sub_results)
        ) + unverified_note + truncation_note
        primary_explanation = combined_explanation
    else:
        combined_explanation = primary_verdict.get("explanation", "") + truncation_note
        primary_explanation = combined_explanation

    t_exp = time.perf_counter()
    explanation_result = explain_verdict(
        claim=claim,
        verdict=overall_verdict,
        confidence=overall_confidence,
        explanation=combined_explanation,
        judge_result=primary_judge,
    )
    timings["explain"] = round(time.perf_counter() - t_exp, 4)
    explainer_model = explanation_result.pop("model_used", None)

    calibrated_confidence, raw_confidence = apply_calibration(overall_confidence)
    overall_confidence = calibrated_confidence

    timings["total"] = round(time.perf_counter() - req_start, 4)

    meta = {
        "timings": timings,
        "model_used": {
            "decomposer": decomposer_model,
            "verdict": verdict_models,
            "judge": judge_models,
            "explainer": explainer_model,
        },
    }
    if use_query_rewrite:
        meta["rewritten_queries"] = rewritten_queries
    if use_evidence_weighting:
        meta["evidence"] = evidence_meta
    if raw_confidence is not None:
        meta["raw_confidence"] = raw_confidence
        meta["calibrated"] = True
    abstain_threshold = parse_optional_float_env("ABSTAIN_THRESHOLD")
    abstained = False
    if abstain_threshold is not None and meta.get("calibrated") and overall_confidence < abstain_threshold:
        abstained = True
        meta["abstained"] = True
        meta["abstain_threshold"] = abstain_threshold
    if truncated_sub_claims:
        meta["truncated_sub_claims"] = truncated_sub_claims

    response_payload = {
        "verdict": overall_verdict,
        "confidence": overall_confidence,
        "explanation": primary_explanation,
        "citations": primary_verdict.get("citations", []),
        "papers": primary_papers,
        "judge": primary_judge,
        "decomposition": decomposition,
        "sub_results": sub_results,
        "plain_english": explanation_result.get("plain_english", ""),
        "takeaway": explanation_result.get("takeaway", ""),
        "evidence_strength": explanation_result.get("evidence_strength", ""),
        "cached": False,
        "meta": meta,
    }

    if (
        cache is not None
        and not abstained
        and all(papers_by_idx)
        and overall_verdict != "ERROR"
        and not any(sr["verdict"] == "ERROR" for sr in sub_results)
    ):
        try:
            cache.setex(cache_key, CACHE_TTL, json.dumps(response_payload))
        except Exception as e:
            logger.warning("[Redis] Cache write failed, skipping cache: %s", e)

    return attach_disclaimer(response_payload)
