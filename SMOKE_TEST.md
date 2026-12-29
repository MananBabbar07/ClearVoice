# ClearVoice Live Smoke Test Report

## Environment

| Property | Value |
|----------|-------|
| Python | `3.9.13` |
| OS | `Windows-10-10.0.26300-SP0` |
| CPU | `14` physical / `20` logical cores |
| RAM | `15.72 GB` |
| Caching (`REDIS_URL`) | Disabled (not passed to server; `dotenv.load_dotenv` stubbed in launch wrapper so `.env`'s `REDIS_URL` was not loaded) |
| Auth (`API_KEYS`) | Unset (`ENV=dev`) |
| Dataset | `benchmark_smoke.json` (10 claims sampled from `benchmark_scifact.json`, seed `42`: `true=4`, `false=3`, `insufficient=3`) |
| Extra sample claim | `"Vitamin D supplementation reduces the risk of acute respiratory infections"` |
| Benchmark delay | `BENCHMARK_DELAY=2` |
| `psutil` | `7.2.2` (installed in `venv` only; `requirements.txt` unchanged) |

---

## Check Results

| # | Check | Result | Evidence |
|---|-------|--------|----------|
| 1 | Server starts and `/health` returns `200` for both configs; startup time & RSS after startup | **PASS** | `baseline`: healthy in `3.12s`, `200 {"status": "ok", "redis": "unavailable"}`, RSS `67.92 MB`, port 8000 freed after stop. `both`: healthy in `2.6s`, `200 {"status": "ok", "redis": "unavailable"}`, RSS `67.92 MB`, port 8000 freed after stop. |
| 2 | `both` sample response: `meta.rewritten_queries` has 1–3 distinct non-empty queries per sub-claim; every paper has numeric `rerank_score` sorted descending | **PASS** | `meta.rewritten_queries` has 1 sub-claim with 3 distinct non-empty queries. All 5 papers have numeric `rerank_score` logits sorted strictly descending: `[16.0261, 16.0218, 16.0182, 16.0002, 15.9583]`. |
| 3 | `baseline` sample response: `meta.rewritten_queries` is absent or empty and no paper has `rerank_score` | **FAIL** | No paper has `rerank_score` (`False` for all 5 papers), **but** `meta.rewritten_queries` is present and non-empty: `[["Vitamin D supplementation reduces the risk of acute respiratory infections"]]`. |
| 4 | Counts of `ERROR`, `INSUFFICIENT EVIDENCE`, and fallback model hits per config | **PASS (0 errors)** | `baseline`: `ERROR=0`, `INSUFFICIENT EVIDENCE=5`, fallback model hits=`0` (server log: `20x openai/gpt-oss-120b`, `6x openai/gpt-oss-20b`; sample used primary models only). `both`: `ERROR=0`, `INSUFFICIENT EVIDENCE=2`, fallback model hits=`0` (server log: `45x openai/gpt-oss-120b`, `11x openai/gpt-oss-20b`; sample used primary models only). Note: `benchmark.py` does not persist `meta.model_used` in `smoke_<config>.json`, so per-run fallback counts are derived from `groq_client` logs. |
| 5 | Warning/error lines (rewriter fallback, reranker fallback, Entrez retries, 429, tracebacks) | **PASS (no fallbacks/tracebacks)** | `rewriter_fallback=0`, `reranker_fallback=0`, `entrez_retry=0`, `tracebacks=0` in both configs. Groq SDK retried `4` HTTP `429` responses in `baseline` and `4` HTTP `429` responses in `both` without triggering `groq_client` model fallback. See quoted log lines below. |
| 6 | Accuracy (`correct/10`), latency `avg`/`p50`/`p95`, side-by-side per-claim verdicts | **RECORDED** | `baseline`: `6/10` (`60.0%`), `avg=9.51s`, `p50=6.49s`, `p95=23.12s`. `both`: `8/10` (`80.0%`), `avg=46.38s`, `p50=32.19s`, `p95=131.29s`. |
| 7 | Peak RSS for each config and difference | **RECORDED** | `baseline`: `1182.49 MB` (265 samples). `both`: `1967.23 MB` (973 samples). Difference: **`+784.74 MB`**. |
| 8 | All 10 runs in `both` completed without exceeding the benchmark timeout (`90.0s`) | **FAIL** | Claim `id=58` timed out at `90.0s` on **Attempt 1** and **Attempt 2** (total recorded time `199.25s`, succeeded on Attempt 3) during first-time lazy download/load and CPU inference of `ncbi/MedCPT-Cross-Encoder`. The other 9 claims completed in `7.73s`–`48.23s`. |

---

## Side-by-Side Per-Claim Results

| ID | Expected | `baseline` | `baseline` (s) | `both` | `both` (s) | Claim |
|----|----------|------------|----------------|--------|------------|-------|
| 58 | `INSUFFICIENT EVIDENCE` | `INSUFFICIENT EVIDENCE` | `29.00` | `INSUFFICIENT EVIDENCE` | `199.25` | The ureABIEFGH gene cluster is induced by nickel (II) ion. |
| 29 | `INSUFFICIENT EVIDENCE` | `INSUFFICIENT EVIDENCE` | `2.63` | `INSUFFICIENT EVIDENCE` | `7.73` | Golli-deficient T-cells prefer to differentiate into an anergic phenotype in the adaptive immune response when there are increased levels of Ca2+ in the cytosol. |
| 22 | `FALSE` | `FALSE` | `5.36` | `MISLEADING` | `24.37` | TNFAIP3 is a tumor suppressor in glioblastoma. |
| 14 | `TRUE` | `TRUE` | `7.62` | `TRUE` | `20.57` | Synaptic activity enhances local release of brain derived neurotrophic factor from postsynaptic dendrites. |
| 10 | `INSUFFICIENT EVIDENCE` | `INSUFFICIENT EVIDENCE` | `1.40` | `FALSE` | `16.89` | CCL19 is absent within dLNs. |
| 1 | `FALSE` | `INSUFFICIENT EVIDENCE` | `2.18` | `FALSE` | `48.23` | A high microerythrocyte count raises vulnerability to severe anemia in homozygous alpha (+)- thalassemia trait subjects. |
| 51 | `TRUE` | `INSUFFICIENT EVIDENCE` | `2.49` | `TRUE` | `43.33` | Enhanced early production of inflammatory chemokines improves viral control in the lung. |
| 9 | `TRUE` | `MISLEADING` | `12.80` | `TRUE` | `39.03` | Participating in six months of physical activity improves cognitive functioning. |
| 16 | `FALSE` | `FALSE` | `15.64` | `FALSE` | `35.46` | LDL cholesterol has no involvement in the development of cardiovascular disease. |
| 12 | `TRUE` | `MISLEADING` | `15.93` | `TRUE` | `28.91` | N348I mutations cause resistance to zidovudine (AZT). |

### Sample Request Details (`Vitamin D supplementation reduces the risk of acute respiratory infections`)

* **`baseline`** (`23.29s`, HTTP `200`, `cached=False`):
  * `verdict`: `MISLEADING`, `confidence`: `0.7`
  * `meta.rewritten_queries`: `[["Vitamin D supplementation reduces the risk of acute respiratory infections"]]`
  * `meta.model_used`: `{"decomposer": "openai/gpt-oss-120b", "verdict": ["openai/gpt-oss-120b"], "judge": ["openai/gpt-oss-20b"], "explainer": "openai/gpt-oss-120b"}`
  * `papers` (`pmid`, `similarity`, has `rerank_score`): `[('28202713', 0.7, False), ('32252338', 0.7, False), ('42037591', 0.69, False), ('30675873', 0.68, False), ('37408991', 0.67, False)]`
* **`both`** (`44.85s`, HTTP `200`, `cached=False`):
  * `verdict`: `MISLEADING`, `confidence`: `0.62`
  * `meta.rewritten_queries`:
    1. `("vitamin D" OR cholecalciferol) AND (supplement*) AND ("acute respiratory infection" OR "respiratory tract infection") AND (reduce* OR prevent*)`
    2. `vitamin D supplementation respiratory infection`
    3. `"Vitamin D"[Mesh] OR "Cholecalciferol"[Mesh] AND "Respiratory Tract Infections"[Mesh] AND "Prevention & Control"[Mesh]`
  * `meta.model_used`: `{"decomposer": "openai/gpt-oss-120b", "verdict": ["openai/gpt-oss-120b"], "judge": ["openai/gpt-oss-20b"], "explainer": "openai/gpt-oss-120b"}`
  * `papers` (`pmid`, `similarity`, `rerank_score`): `[('39993397', 0.67, 16.0261), ('33798465', 0.64, 16.0218), ('28202713', 0.7, 16.0182), ('30675873', 0.68, 16.0002), ('41549871', 0.57, 15.9583)]`

---

## Quoted Warning, 429, Retry, and Error Log Lines

### `baseline`
* Rewriter fallback lines: **0**
* Reranker fallback lines: **0**
* Entrez retry lines: **0**
* Unhandled tracebacks / `ERROR:`: **0**
* Benchmark client retries/timeouts: **0**
* Groq HTTP 429 / SDK retry lines (**8** lines, 4 events):
```text
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 6.000000 seconds
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 6.000000 seconds
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 6.000000 seconds
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 6.000000 seconds
```
* Expected dev/no-Redis warnings (**13** lines):
```text
WARNING:backend.main:[ClientKey] API_KEYS not set, running in open dev mode. (x1)
WARNING:backend.main:[Redis] REDIS_URL not set, running without cache. (x1)
WARNING:backend.main:[RateLimit] Redis unavailable, failing open. (x11)
```

### `both`
* Rewriter fallback lines: **0**
* Reranker fallback lines: **0**
* Entrez retry lines: **0**
* Unhandled tracebacks / `ERROR:`: **0**
* Non-dev library warnings (**3** lines):
```text
WARNING:sentence_transformers.cross_encoder.util:The CrossEncoder `default_activation_function` argument was renamed and is now deprecated, please use `activation_fn` instead.
WARNING:huggingface_hub.file_download:Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
WARNING:huggingface_hub.file_download:Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
```
* Groq HTTP 429 / SDK retry lines (**8** lines, 4 events):
```text
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 6.000000 seconds
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 2.000000 seconds
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 2.000000 seconds
INFO:httpx:HTTP Request: POST https://api.groq.com/openai/v1/chat/completions "HTTP/1.1 429 Too Many Requests"
INFO:groq._base_client:Retrying request to /openai/v1/chat/completions in 6.000000 seconds
```
* Benchmark client retries/timeouts (**2** lines, both on claim `id=58`):
```text
Attempt 1 error: HTTPConnectionPool(host='127.0.0.1', port=8000): Read timed out. (read timeout=90.0)
Attempt 2 error: HTTPConnectionPool(host='127.0.0.1', port=8000): Read timed out. (read timeout=90.0)
```
* Expected dev/no-Redis warnings (**15** lines):
```text
WARNING:backend.main:[ClientKey] API_KEYS not set, running in open dev mode. (x1)
WARNING:backend.main:[Redis] REDIS_URL not set, running without cache. (x1)
WARNING:backend.main:[RateLimit] Redis unavailable, failing open. (x13)
```

---

## Final Verdict

**FAIL** — Failing check: **Check 3** (`baseline` sample response returned non-empty `meta.rewritten_queries: [["Vitamin D supplementation reduces the risk of acute respiratory infections"]]` instead of absent or empty). Check 8 also failed (`both` claim `id=58` timed out at `90.0s` on Attempts 1 and 2 before succeeding on Attempt 3). Zero `ERROR` verdicts and zero unhandled tracebacks occurred in either config.
