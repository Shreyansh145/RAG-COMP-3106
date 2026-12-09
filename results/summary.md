# AskMyDocs QASPER evaluation

Seed 3106 · embedder `sentence-transformers/all-MiniLM-L6-v2` · chunk 250 words, overlap 50 · run 2026-12-09 16:24 · 56.5 min

## Data

| split | papers | questions | answerable | unanswerable | ties skipped | evidence aligned | unaligned | words/paper | fixed chunks/paper | paragraph chunks/paper |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 100 | 329 | 301 | 28 | 28 | 736 | 63 | 3396 | 17.2 | 22.4 |
| dev | 100 | 340 | 321 | 19 | 21 | 677 | 76 | 3548 | 18.1 | 23.2 |
| train | 150 | 409 | 362 | 47 | 0 | 573 | 54 | 3919 | 19.9 | 25.3 |

## Retrieval (dev)

| chunking | method | n | R@1 | R@3 | R@5 | MRR@10 |
|---|---|---|---|---|---|---|
| fixed | bm25 | 304 | 27.6% | 56.9% | 76.0% | 0.464 |
| fixed | dense | 304 | 35.5% | 62.2% | 76.3% | 0.525 |
| fixed | hybrid | 304 | 34.9% | 65.8% | 78.6% | 0.528 |
| paragraph | bm25 | 304 | 21.1% | 52.3% | 71.7% | 0.410 |
| paragraph | dense | 304 | 30.6% | 57.2% | 70.4% | 0.477 |
| paragraph | hybrid | 304 | 32.6% | 60.9% | 74.7% | 0.505 |

## Retrieval (test)

| chunking | method | n | R@1 | R@3 | R@5 | MRR@10 |
|---|---|---|---|---|---|---|
| fixed | bm25 | 288 | 27.8% | 61.8% | 78.8% | 0.482 |
| fixed | dense | 288 | 34.4% | 68.4% | 80.6% | 0.540 |
| fixed | hybrid | 288 | 35.1% | 70.8% | 81.9% | 0.554 |
| paragraph | bm25 | 288 | 25.7% | 55.2% | 72.6% | 0.448 |
| paragraph | dense | 288 | 33.0% | 59.7% | 76.0% | 0.509 |
| paragraph | hybrid | 288 | 38.5% | 66.7% | 79.9% | 0.556 |

Selected on dev (best R@3): **fixed chunks + hybrid search**

## Abstention (test)

Positive class = unanswerable. Thresholds chosen on dev (max F1).

| rule | threshold | abstain rate | precision | recall | F1 | AUROC | false abstentions | unanswerable answered | unsupported answer rate |
|---|---|---|---|---|---|---|---|---|---|
| no abstention | -inf | 0.0% | 0.0% | 0.0% | 0.0% | n/a | 0 (0.0%) | 28 | 35.4% |
| dense-score threshold | 0.225 | 17.6% | 5.2% | 10.7% | 7.0% | 0.503 | 55 (18.3%) | 25 | 34.2% |
| logistic regression | 0.439 | 17.3% | 3.5% | 7.1% | 4.7% | 0.499 | 55 (18.3%) | 26 | 34.5% |

Risk-coverage (lower AURC is better): dense-score threshold 0.324, logistic regression 0.323, random (no signal) 0.354  
Plot: `risk_coverage.png`

Logistic-regression coefficients (standardised features, + = more likely unanswerable): top_dense -0.41, dense_gap +0.02, mean_top3_dense +0.17, top_bm25 +0.01

## Efficiency

Model load 20.2s · indexing 0.81s/paper (both chunkings) · median search latency: bm25 3 ms, dense 47 ms, hybrid 50 ms

## Answer generation (test sample of 100 questions, model `gemini-3.1-flash-lite`)

| variant | n | errors | F1 (all answerable) | F1 (when answered) | LLM false abstention | LLM abstains on unanswerable | combined false abstention | combined abstains on unanswerable | evidence retrieved but F1<0.2 | median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| no_retrieval | 100 | 0 | 0.128 | 0.177 | 27.6% | 84.6% | 27.6% | 84.6% | 0 | 1.30s |
| rag_top1 | 100 | 0 | 0.145 | 0.248 | 41.4% | 84.6% | 55.2% | 84.6% | 8 | 1.82s |
| rag_top3 | 100 | 0 | 0.221 | 0.264 | 16.1% | 76.9% | 31.0% | 76.9% | 22 | 1.54s |

`combined` = abstain if the retrieval threshold fires OR the LLM declines.
