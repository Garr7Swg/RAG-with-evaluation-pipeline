# RAG Evaluation Report

**Generated:** 2026-12-02T15:40:06+00:00
**Commit:** `3dbe57b3def2`
**Judge:** `heuristic` (answer mode: `extractive`)
**Gate:** ✅ PASS

## Metrics

| Metric | Score |
| --- | --- |
| `faithfulness` | 1.000 |
| `answer_relevancy` | 0.695 |
| `context_recall` | 0.943 |
| `numeric_fidelity` | 1.000 |
| `hit_rate` | 1.000 |
| `mrr` | 1.000 |
| `context_precision` | 0.438 |
| `abstention_accuracy` | 0.900 |
| `answer_rate` | 0.800 |
| `mean_latency_ms` | 1127.300 |

## Gate

✅ PASS

- none

## Configuration

| Setting | Value |
| --- | --- |
| LLM | `ollama` / `qwen2.5:3b-instruct` |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Chunk size | 1400 chars (semantic p88) |
| Final top-k | 5 |
| Python | 3.12.16 |

## Notes

- Answer mode is `extractive`: a deterministic no-LLM baseline is used so the gate can run on a CI runner without a model server. Faithfulness here reflects extractive grounding, not generative quality.

## Per-question results

| # | Behaviour | Latency (ms) | Answer (truncated) |
| --- | --- | --- | --- |
| `q01` | answered | 6235 | Consolidated revenue for fiscal year 2024 was $4,812 million, an increase of 7.4% from $4,480 million in fiscal year 2023. [2] |
| `q02` | answered | 858 | Adjusted EBITDA margin 17.5% 17.2% +30 bps [4] |
| `q03` | answered | 982 | Net income was $388 million and diluted earnings per share were $2.41. [1] |
| `q04` | answered | 1022 | 1. Consolidated Net Leverage Ratio: 1.61 to 1.00 (covenant maximum 3.50 to 1.00) - COMPLIANT. 2. Consolidated Interest Coverage Ratio: 6.8 to 1.00 (covenant min |
| `q05` | answered | 997 | 1. Consolidated Net Leverage Ratio: 1.61 to 1.00 (covenant maximum 3.50 to 1.00) - COMPLIANT. 2. Consolidated Interest Coverage Ratio: 6.8 to 1.00 (covenant min |
| `q06` | answered | 1007 | $1,250,000,000 at any time outstanding. The Revolving Credit Facility matures on June 30, 2031. [1] |
| `q07` | answered | 1011 | The Borrower shall not make restricted payments in any fiscal year [1] |
| `q08` | answered | 917 | Section 8.3 Cross-Default [1] |
| `q09` | answered | 1003 | Refrigerant charge 480 kg per circuit [2] |
| `q10` | answered | 584 | Oil change (POE ISO 68, 38 L) 4,000 operating hours or 12 months, whichever comes first [1] |
| `q11` | answered | 848 | When reinstalling the bearing cap bolts, torque them to **45 N·m** in a star pattern in two passes. [1] |
| `q12` | answered | 625 | E-41 Condenser water flow loss Check pump status, strainer and differential pressure switch [1] |
| `q13` | answered | 589 | A condenser approach temperature above **4.2 K** triggers a maintenance alarm; it usually indicates [1] |
| `q14` | answered | 815 | The CX-900 achieves 0.52 kW/ton at full load under AHRI 550/590 conditions. Part-load performance [1] |
| `q15` | answered | 869 | The audit opinion was unqualified: the financial statements present fairly, in all material respects, the financial position of the Company in accordance with a |
| `q16` | answered | 806 | For fiscal year 2025, management expects revenue of $5,050 million to $5,200 million, an adjusted EBITDA margin of 17.8% to 18.2%, an effective tax rate of 23.5 |
| `q17` | answered | 933 | For fiscal year 2025, management expects revenue of $5,050 million to $5,200 million, an adjusted EBITDA margin of 17.8% to 18.2%, an effective tax rate of 23.5 |
| `q18` | answered | 986 | 4. Restricted Payments made in fiscal 2024: $184,000,000 (basket $250,000,000) - COMPLIANT. [1] |
| `q19` | abstained | 657 | I don't know. The provided documents do not contain enough information to answer this question. |
| `q20` | abstained | 801 | I don't know. The provided documents do not contain enough information to answer this question. |
