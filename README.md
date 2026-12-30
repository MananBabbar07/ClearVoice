---
title: ClearVoice API
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# ClearVoice — AI-Powered Medical Misinformation Checker

> **Disclaimer:** Not medical advice. Research tool only.

<p align="center">
  <b>Verify health claims using live peer-reviewed medical evidence.</b>
</p>

<p align="center">
  <a href="https://clear-voice-five.vercel.app">Live Demo</a> •
  <a href="https://manan77709-clearvoice-api.hf.space">API</a>
</p>

<p align="center">
  <a href="https://github.com/<OWNER>/<REPO>/actions/workflows/ci.yml">
    <img src="https://github.com/<OWNER>/<REPO>/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="https://codecov.io/gh/<OWNER>/<REPO>">
    <img src="https://codecov.io/gh/<OWNER>/<REPO>/branch/main/graph/badge.svg" alt="Coverage" />
  </a>
</p>

---

## Overview

**ClearVoice** is an AI-powered medical misinformation checker that evaluates health claims against **live peer-reviewed PubMed research** using a multi-agent retrieval and reasoning pipeline.

Unlike traditional RAG systems that rely on a static vector database, ClearVoice searches **PubMed in real time**, retrieves relevant studies, evaluates their quality, and generates an evidence-based verdict with transparent reasoning.

Every response includes:

- Final verdict (`TRUE`, `FALSE`, `MISLEADING`, or `INSUFFICIENT EVIDENCE`)
- Supporting and contradicting research papers with PMID links
- Study types and evidence quality scores (1–5)
- Plain-English explanation and practical takeaway
- Per-stage timings (`meta.timings`)
- Medical disclaimer (`Not medical advice. Research tool only.`)

---

## Features

### Live Medical Evidence Retrieval

- Searches PubMed in real time via Biopython Entrez
- Optional query rewriting (`QUERY_REWRITE`, default `1`): generates up to 2 PubMed queries (one precise boolean query with parenthesized `OR` groups, one short keyword query), unions and deduplicates PMIDs up to a 30-paper candidate pool, then fetches abstracts
- Uses PubMedBERT (**NeuML/pubmedbert-base-embeddings**, 768-d) loaded lazily on first use (pre-downloaded into the Docker image)
- Cosine similarity filtering via `SIM_THRESHOLD` (default `0.30`), returning cosine-ranked `top_k=5`

### Multi-Agent AI Pipeline

| Agent | Responsibility |
|-------|----------------|
| **Decomposer Agent** | Splits complex claims (> 8 words with independent assertions) into up to 3 sub-claims (reports extras in `meta.truncated_sub_claims`) |
| **Query Rewriter Agent** | Converts a sub-claim into up to 2 validated PubMed search queries when `QUERY_REWRITE=1` |
| **Verdict Agent** | Evaluates each sub-claim against retrieved studies (`TRUE` / `FALSE` / `MISLEADING` / `INSUFFICIENT EVIDENCE`) |
| **Judge Agent** | Scores evidence quality (1–5) and determines per-study stance (`SUPPORTS` / `CONTRADICTS` / `NEUTRAL`) |
| **Explainer Agent** | Translates verdicts and evidence notes into plain English with a practical takeaway |

### Multi-Model LLM Fallback

If a Groq model is rate-limited, returns an auth error, or becomes unavailable (`404`), ClearVoice automatically falls back to the next model and skips `404` models for the process lifetime:

```
openai/gpt-oss-120b
      ↓
openai/gpt-oss-20b
```

*(The Judge Agent uses the fixed reversed order: `openai/gpt-oss-20b` → `openai/gpt-oss-120b`.)*

### Client Keys, Rate Limiting & Caching

- **Public Client Keys (`X-API-Key`)**: Optional comma-separated `API_KEYS` check on `POST /verify` (dev mode allows open access with a startup warning when unset). `VITE_API_KEY` is baked into the frontend JavaScript bundle and is readable by anyone—it is a **public client key, not secret auth**. Issue separate keys for real external clients. `GET /` and `GET /health` remain public.
- **Rate Limiting (primary protection)**: Atomic Redis fixed-window limiter (`pipeline`: `SET NX EX 60` + `INCR`) per hashed client key, or per client IP (`X-Forwarded-For` first entry, falling back to `request.client.host`) when no key is sent. Defaults to `10` requests/minute (`RATE_LIMIT_PER_MIN`), returning HTTP `429` with `Retry-After`. Fails open if Redis is unavailable.
- **Strict CORS**: Requires `ALLOWED_ORIGINS` in production; defaults to `http://localhost:5173` only when `ENV=dev`.
- **Redis Caching**: Repeated claims are cached for 24 hours under normalized `v2:` keys for sub-100ms responses. `meta.disclaimer` is attached at response time rather than stored in cached payloads so older cache entries always include it.

---

## System Architecture

```
                    User Claim
                        │
                        ▼
           Client Key & Rate Limit
                        │
                        ▼
              Redis Cache Lookup
               │              │
             Hit             Miss
               │              ▼
         Return Cached   Decomposer (> 8 words)
             Result            │
                               ▼
              Query Rewriter (QUERY_REWRITE=1)
                               │
                               ▼
                 Live PubMed Retrieval
                               │
                               ▼
          PubMedBERT Embeddings (768-d)
                               │
                               ▼
           Cosine-Ranked Top 5 Papers
                               │
             ┌─────────────────┴─────────────────┐
             ▼                                   ▼
      Verdict Agent                     Judge Agent
             │                                   │
             └───────────────┬───────────────────┘
                             ▼
                  Verdict Override Logic
              (Mixed Evidence → MISLEADING)
                             │
                             ▼
                    Explainer Agent
                             │
                             ▼
              Cache in Redis & Return JSON
```

---

## Limitations

- **Not medical advice. Research tool only.** ClearVoice summarizes peer-reviewed abstracts for informational exploration and should never replace clinical judgment or a licensed healthcare professional.
- **Abstract-level evidence only**: Evaluation uses PubMed titles and truncated abstracts (`smart_slice`), not full-text articles, appendices, or raw clinical datasets.
- **Live PubMed sensitivity**: Search results depend on NCBI PubMed query matching and indexing at the time of the request.
- **Sub-claim cap**: Compound claims are capped at 3 evaluated sub-claims; additional sub-claims are reported in `meta.truncated_sub_claims`.
- **LLM variability**: Verdicts, stance labels, and explanations are generated by LLMs and may occasionally misinterpret nuanced statistical findings.
- **No external clinical guidelines**: Unpublished trials, proprietary guidelines, and non-PubMed literature are not searched.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | React 19 + Vite + Tailwind CSS |
| Backend | FastAPI + Uvicorn |
| Deployment | Hugging Face Spaces (backend), Vercel (frontend), Upstash Redis |
| Embeddings | `NeuML/pubmedbert-base-embeddings` (768-d) |
| Retrieval | Live PubMed + Biopython Entrez |
| LLM | Groq API (`openai/gpt-oss-120b` → `openai/gpt-oss-20b`) |
| Cache & Rate Limiting | Upstash Redis |
| Testing & CI | pytest, Vitest, ruff, ESLint, GitHub Actions |

---

## Project Structure

```
ClearVoice
├── backend
│   ├── main.py
│   └── app
│       ├── groq_client.py
│       ├── retrieval.py
│       ├── utils.py
│       ├── verify.py
│       └── agents
│           ├── decomposer.py
│           ├── explainer.py
│           ├── judge.py
│           └── query_rewriter.py
├── frontend-react
├── legacy
│   ├── frontend
│   ├── accuracy.py
│   ├── database.py
│   ├── ingest.py
│   ├── migrate.py
│   ├── phase1_baseline.csv
│   └── setup_supabase.py
├── scripts
│   ├── ablation.py
│   ├── retrieval_diagnostic.py
│   ├── sample_pubhealth.py
│   └── sample_scifact.py
├── tests
├── benchmark.py
├── BENCHMARKS.md
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Installation & Configuration

### Clone & Install

```bash
git clone https://github.com/MananBabbar07/ClearVoice.git
cd ClearVoice
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

### Environment Variables

Backend (`.env` / Hugging Face Spaces secrets — see `backend/.env.example`):

```env
GROQ_API_KEY=your_groq_key
NCBI_EMAIL=your_email
NCBI_API_KEY=optional_ncbi_key
REDIS_URL=your_upstash_redis_url
ALLOWED_ORIGINS=https://clear-voice-five.vercel.app
API_KEYS=optional_comma_separated_public_client_keys
RATE_LIMIT_PER_MIN=10
SIM_THRESHOLD=0.30
QUERY_REWRITE=1
PINNED_MODEL=
MODEL_DECOMPOSER=
MODEL_REWRITER=
MODEL_VERDICT=
MODEL_JUDGE=
MODEL_EXPLAINER=
ENV=dev
```

* `GROQ_API_KEY`: Groq API key used by all LLM agents.
* `NCBI_EMAIL`: Contact email sent to NCBI Entrez API for PubMed requests.
* `NCBI_API_KEY`: Optional NCBI key to raise Entrez rate limits.
* `REDIS_URL`: Optional Redis connection URL for 24h caching and atomic rate limiting.
* `ALLOWED_ORIGINS`: Comma-separated allowed CORS origins (required in production).
* `API_KEYS`: Optional comma-separated public client keys checked via `X-API-Key`.
* `RATE_LIMIT_PER_MIN`: Fixed-window rate limit per client key or IP (default `10`).
* `SIM_THRESHOLD`: Minimum PubMedBERT cosine similarity for retrieved abstracts (default `0.30`).
* `QUERY_REWRITE`: Toggle LLM PubMed query rewriting (`1` on, `0` off; default `1`).
* `PINNED_MODEL`: Optional global Groq model used by any agent without its own variable (no fallback).
* `MODEL_DECOMPOSER`: Optional pinned Groq model for the decomposer agent.
* `MODEL_REWRITER`: Optional pinned Groq model for the query rewriter agent.
* `MODEL_VERDICT`: Optional pinned Groq model for the verdict agent.
* `MODEL_JUDGE`: Optional pinned Groq model for the judge agent.
* `MODEL_EXPLAINER`: Optional pinned Groq model for the explainer agent.
* `ENV`: Environment mode (`dev` allows `http://localhost:5173` CORS when `ALLOWED_ORIGINS` is unset).

Frontend (`frontend-react/.env` / Vercel env vars):

```env
VITE_API_URL=https://manan77709-clearvoice-api.hf.space
VITE_API_KEY=optional_public_client_key
```

> **Note:** `VITE_API_KEY` is bundled into client-side JavaScript and visible to end users. Treat it as a public client key (not a secret). Rate limiting is the real abuse protection; issue separate keys in `API_KEYS` for external clients.

### Run Locally

```bash
uvicorn backend.main:app --reload
```

```bash
cd frontend-react
npm install
npm run dev
```

### Run Tests, Lint & Ablation

```bash
ruff check backend tests scripts benchmark.py
pytest --cov=backend --cov-report=term-missing
python scripts/ablation.py --configs baseline rewrite_only --datasets benchmark_scifact.json benchmark_pubhealth.json --limit 5
```

```bash
cd frontend-react
npm run lint
npm test
npm run build
```

---

## Legacy Phase 1 Files

Phase 1 offline ingestion, Postgres/Supabase pgvector scripts, the initial Streamlit app, and the CSV baseline scorer live in `legacy/`. They are not imported by the live API or included in the Docker image.

---

## Future Work

- Voice-based medical verification
- Browser extension
- Expanded biomedical benchmark evaluation
- Medical citation export & PDF report generation
- User authentication and saved history

---

## Author

**Manan Babbar** — https://github.com/MananBabbar07
