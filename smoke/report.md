# Evaluation (all split)

embedder `sentence-transformers` · generator `extractive` · top_k 4 · chunk 220 tokens · judge offline word-match proxy · **13 questions** (factoid: 5, paraphrase: 4, unanswerable: 2, followup: 2)

Values are mean [95% bootstrap CI over questions]. With few questions the intervals are wide: differences between configs are only meaningful when the paired-difference interval below excludes 0.

| config | evidence hit@4 | MRR | answer correct (proxy) | citation top-1 | correct abstain | p50 / p95 ms | $/query | tokens/query |
|---|---|---|---|---|---|---|---|---|
| vector | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.55 [0.27, 0.82] | 0.64 [0.36, 0.91] | 1.00 [1.00, 1.00] | 13.8 / 15.4 | 0.0 | 33.4 |
| bm25 | 0.64 [0.36, 0.91] | 0.64 [0.36, 0.91] | 0.55 [0.27, 0.82] | 0.64 [0.36, 0.91] | 1.00 [1.00, 1.00] | 0.5 / 1.1 | 0.0 | 23.0 |
| hybrid | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.55 [0.27, 0.82] | 0.64 [0.36, 0.91] | 1.00 [1.00, 1.00] | 14.6 / 18.2 | 0.0 | 33.0 |
| hybrid+rerank | 1.00 [1.00, 1.00] | 0.95 [0.86, 1.00] | 0.55 [0.27, 0.82] | 0.64 [0.36, 0.91] | 1.00 [1.00, 1.00] | 15.5 / 18.2 | 0.0 | 33.0 |
| hybrid+rerank+rewrite | 1.00 [1.00, 1.00] | 0.91 [0.77, 1.00] | 0.64 [0.36, 0.91] | 0.64 [0.36, 0.91] | 1.00 [1.00, 1.00] | 18.0 / 29.8 | 0.0 | 35.8 |

### Paired difference vs `vector` (mean change [95% CI]; * = interval excludes 0)

| config | Δ evidence hit | Δ answer correct |
|---|---|---|
| bm25 | -0.36 [-0.64, -0.09] * | 0.00 [0.00, 0.00] |
| hybrid | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid+rerank | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid+rerank+rewrite | 0.00 [0.00, 0.00] | 0.09 [0.00, 0.27] |

### Evidence hit by question type

| config | factoid | paraphrase | multi-chunk | followup |
|---|---|---|---|---|
| vector | 1.0 | 1.0 | – | 1.0 |
| bm25 | 1.0 | 0.25 | – | 0.5 |
| hybrid | 1.0 | 1.0 | – | 1.0 |
| hybrid+rerank | 1.0 | 1.0 | – | 1.0 |
| hybrid+rerank+rewrite | 1.0 | 1.0 | – | 1.0 |

**Bias check.** Mean word overlap between questions and their evidence quotes is **0.232**. That is moderate/low, so keyword matching is not trivially favoured.
