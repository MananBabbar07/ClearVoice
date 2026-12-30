# Retrieval Diagnostic Report

Stratified sample diagnostic measuring PubMed retrieval recall and `SIM_THRESHOLD` filtering.

## `benchmark_scifact.json` (n=45, limit=15/label, seed=42, threshold=0.3)

| Label | n | Zero Raw PMIDs | Zero Rewritten PMIDs | Zero After Sim Filter |
|-------|---|----------------|----------------------|-----------------------|
| `FALSE` | 15 | 5 (33.33%) | 0 (0.0%) | 0 (0.0%) |
| `INSUFFICIENT EVIDENCE` | 15 | 10 (66.67%) | 2 (13.33%) | 3 (20.0%) |
| `TRUE` | 15 | 4 (26.67%) | 2 (13.33%) | 2 (13.33%) |

## `benchmark_pubhealth.json` (n=56, limit=15/label, seed=42, threshold=0.3)

| Label | n | Zero Raw PMIDs | Zero Rewritten PMIDs | Zero After Sim Filter |
|-------|---|----------------|----------------------|-----------------------|
| `FALSE` | 14 | 13 (92.86%) | 7 (50.0%) | 8 (57.14%) |
| `INSUFFICIENT EVIDENCE` | 14 | 14 (100.0%) | 5 (35.71%) | 9 (64.29%) |
| `MISLEADING` | 14 | 14 (100.0%) | 4 (28.57%) | 5 (35.71%) |
| `TRUE` | 14 | 11 (78.57%) | 4 (28.57%) | 5 (35.71%) |

