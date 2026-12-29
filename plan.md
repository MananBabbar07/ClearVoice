# ClearVoice Pass 2 Plan: Cleanup, Security, and Decomposer Fix

## Constraints
- Do not modify `backend/app/retrieval.py`, `backend/app/verify.py`, `backend/app/agents/judge.py`, or benchmark files (`benchmark.py`, `benchmark_*.json`, `scripts/sample_*.py`).
- Python 3.9 compatibility (`typing.Optional`, no `X | Y` unions, no `match`).
- No code comments or docstrings in any code or test files.
- Keep frontend JSON schema backward compatible except for new `meta.disclaimer` and `meta.truncated_sub_claims`.
- Keep all tests passing, backend coverage >= 80%, and `ruff` clean.

## Task 1: Repo Cleanup
1. Move legacy Phase 1 files to `legacy/`:
   - `backend/app/database.py` -> `legacy/database.py`
   - `backend/app/ingest.py` -> `legacy/ingest.py`
   - `setup_supabase.py` -> `legacy/setup_supabase.py`
   - `migrate.py` -> `legacy/migrate.py`
   - `accuracy.py` -> `legacy/accuracy.py`
   - `phase1_baseline.csv` -> `legacy/phase1_baseline.csv`
   - `frontend/` -> `legacy/frontend/`
2. Update `pyproject.toml`:
   - Ruff `extend-exclude = ["legacy"]`.
   - Coverage `omit = ["legacy/*"]`.
3. Update `Dockerfile` to copy `backend/` explicitly (`COPY backend ./backend`) so legacy files are excluded from the image.
4. Update `README.md`:
   - Replace old Llama model references with `openai/gpt-oss-120b` -> `openai/gpt-oss-20b` (and note Judge uses `openai/gpt-oss-20b` -> `openai/gpt-oss-120b`).
   - Confirm embeddings are `NeuML/pubmedbert-base-embeddings` (768-d) and deployment is Hugging Face Spaces (backend), Vercel (frontend), and Upstash Redis.
   - Update project structure and env var documentation (`API_KEYS`, `RATE_LIMIT_PER_MIN`, `ALLOWED_ORIGINS`, `ENV`, `VITE_API_KEY`).
   - Add `Limitations` section and visible medical disclaimer (`Not medical advice. Research tool only.`).
5. Update `BENCHMARKS.md`:
   - Replace old Llama model references with `openai/gpt-oss-120b` -> `openai/gpt-oss-20b`.
   - Document HF Spaces / Vercel / Upstash Redis deployment.
6. Check `.github/workflows/ci.yml`: no path changes needed since CI targets `backend`, `tests`, `benchmark.py`, and `frontend-react`.

## Task 2: Security & Rate Limiting
1. Public client key check on `POST /verify` (`backend/main.py`):
   - Check `X-API-Key` header against comma-separated `API_KEYS` env var using `secrets.compare_digest`.
   - Document `VITE_API_KEY` as a public client key (baked into the JS bundle, not secret auth); issue separate keys for real clients.
   - If `API_KEYS` is unset/empty, allow requests (dev mode) and log a warning at startup.
   - Keep `GET /` and `GET /health` public.
2. Atomic per-key / per-IP Redis fixed-window rate limiting (`backend/main.py`):
   - Use a Redis transaction pipeline (`SET rl_key 0 EX 60 NX` + `INCR rl_key`) so keys always have a TTL.
   - When no key is sent, read client IP from `X-Forwarded-For` (first entry), falling back to `request.client.host`.
   - Default `10` requests per minute, configurable via `RATE_LIMIT_PER_MIN`.
   - Return HTTP `429` with `Retry-After` header when exceeded.
   - Hash API keys with SHA-256 before storing in Redis key names.
   - If Redis is `None` or raises an error, fail open and log a warning.
3. CORS (`backend/main.py`):
   - Default to `[]` when `ALLOWED_ORIGINS` is unset.
   - When `ENV=dev` and `ALLOWED_ORIGINS` is unset, default to `["http://localhost:5173"]`.
   - Test by reloading `backend.main` per case and inspecting middleware origins.
4. Medical disclaimer:
   - Attach `meta.disclaimer = "Not medical advice. Research tool only."` at response time (not inside the cached Redis payload) so old cache entries still receive it.
   - Add `DISCLAIMER` and `API_KEY` (`VITE_API_KEY`) to `frontend-react/src/constants.js`.
   - Send `X-API-Key` header from `frontend-react/src/App.jsx` when `API_KEY` is set.
   - Render disclaimer in `frontend-react/src/components/ResultsPanel.jsx` and `frontend-react/src/components/Footer.jsx`.
   - Document `VITE_API_KEY=` in `frontend-react/.env.example`.
5. Add backend tests for client key checks, `X-Forwarded-For` bucketing, atomic TTL rate limiting, `429` + `Retry-After`, Redis-down fail-open, reloaded CORS middleware config, and response-time `meta.disclaimer`. Add frontend test verifying disclaimer renders.

## Task 3: Decomposer Fix
1. `backend/main.py`:
   - Replace `" and "` / `" or "` trigger with `len(claim.split()) > 8`.
   - Replace silent `[:3]` truncation: keep first 3 sub-claims, store dropped ones in `meta.truncated_sub_claims`, and append a note to `explanation` (and `combined_explanation` passed to explainer).
2. `backend/app/agents/decomposer.py`:
   - Update prompt to split only independent assertions that could have different truth values; never split noun lists (e.g. `"salt and pepper"`) or single assertions with compound subjects.
   - Ensure safe fallback to `[claim]` on invalid/empty output or failure.
3. Add tests:
   - Short claim with `"and"` skips decomposer and stays one claim.
   - Long claim (> 8 words) with `"and"` in a noun phrase returning `is_complex: false` stays one claim.
   - True compound claim (> 8 words) splits into multiple `sub_results`.
   - More than 3 sub-claims keeps 3, sets `meta.truncated_sub_claims`, and includes note.
   - Decomposer failure falls back to single claim.

## Verification
- Run `ruff check backend tests benchmark.py`.
- Run `pytest --cov=backend --cov-report=term-missing` (verify >= 80% coverage).
- Run `npm run lint`, `npm test`, and `npm run build` in `frontend-react/`.
- Report results and complete list of changed files.
