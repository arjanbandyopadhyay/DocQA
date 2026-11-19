# Evaluation (all split)

embedder `sentence-transformers` · generator `extractive` · top_k 4 · chunk 220 tokens · judge offline word-match proxy · **9 questions** (factoid: 4, paraphrase: 3, multi-chunk: 2)

Values are mean [95% bootstrap CI over questions]. With few questions the intervals are wide: differences between configs are only meaningful when the paired-difference interval below excludes 0.

| config | evidence hit@4 | MRR | answer correct (proxy) | citation top-1 | correct abstain | p50 / p95 ms | $/query | tokens/query |
|---|---|---|---|---|---|---|---|---|
| vector | 0.89 [0.67, 1.00] | 0.78 [0.56, 1.00] | 0.67 [0.33, 1.00] | 0.89 [0.67, 1.00] | – | 28.0 / 48.6 | 0.0 | 77.4 |
| bm25 | 0.67 [0.33, 1.00] | 0.67 [0.33, 1.00] | 0.56 [0.22, 0.89] | 0.67 [0.33, 1.00] | – | 2.9 / 4.7 | 0.0 | 66.4 |
| hybrid | 0.89 [0.67, 1.00] | 0.89 [0.67, 1.00] | 0.67 [0.33, 1.00] | 0.89 [0.67, 1.00] | – | 27.8 / 30.6 | 0.0 | 75.6 |
| hybrid+rerank | 0.89 [0.67, 1.00] | 0.83 [0.56, 1.00] | 0.67 [0.33, 1.00] | 0.89 [0.67, 1.00] | – | 37.4 / 45.7 | 0.0 | 73.7 |
| hybrid+rerank+rewrite | 0.89 [0.67, 1.00] | 0.83 [0.56, 1.00] | 0.67 [0.33, 1.00] | 0.89 [0.67, 1.00] | – | 44.7 / 57.7 | 0.0 | 73.7 |

### Paired difference vs `vector` (mean change [95% CI]; * = interval excludes 0)

| config | Δ evidence hit | Δ answer correct |
|---|---|---|
| bm25 | -0.22 [-0.56, 0.00] | -0.11 [-0.33, 0.00] |
| hybrid | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid+rerank | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid+rerank+rewrite | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

### Evidence hit by question type

| config | factoid | paraphrase | multi-chunk | followup |
|---|---|---|---|---|
| vector | 0.75 | 1.0 | 1.0 | – |
| bm25 | 0.75 | 0.33 | 1.0 | – |
| hybrid | 0.75 | 1.0 | 1.0 | – |
| hybrid+rerank | 0.75 | 1.0 | 1.0 | – |
| hybrid+rerank+rewrite | 0.75 | 1.0 | 1.0 | – |

**Bias check.** Mean word overlap between questions and their evidence quotes is **0.066**. That is moderate/low, so keyword matching is not trivially favoured.
