# Evaluation (dev split)

embedder `sentence-transformers` · generator `extractive` · top_k 4 · chunk 220 tokens · judge offline word-match proxy · **3 questions** (factoid: 2, multi-chunk: 1)

Values are mean [95% bootstrap CI over questions]. With few questions the intervals are wide: differences between configs are only meaningful when the paired-difference interval below excludes 0.

| config | evidence hit@4 | MRR | answer correct (proxy) | citation top-1 | correct abstain | p50 / p95 ms | $/query | tokens/query |
|---|---|---|---|---|---|---|---|---|
| vector | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] | – | 36.7 / 107.4 | 0.0 | 101.0 |
| bm25 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] | – | 2.4 / 4.5 | 0.0 | 95.3 |
| hybrid | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] | – | 26.9 / 26.9 | 0.0 | 95.3 |
| hybrid+rerank | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] | – | 31.9 / 35.4 | 0.0 | 95.3 |
| hybrid+rerank+rewrite | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] | – | 32.5 / 35.0 | 0.0 | 95.3 |

### Paired difference vs `vector` (mean change [95% CI]; * = interval excludes 0)

| config | Δ evidence hit | Δ answer correct |
|---|---|---|
| bm25 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid+rerank | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid+rerank+rewrite | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

### Evidence hit by question type

| config | factoid | paraphrase | multi-chunk | followup |
|---|---|---|---|---|
| vector | 1.0 | – | 1.0 | – |
| bm25 | 1.0 | – | 1.0 | – |
| hybrid | 1.0 | – | 1.0 | – |
| hybrid+rerank | 1.0 | – | 1.0 | – |
| hybrid+rerank+rewrite | 1.0 | – | 1.0 | – |

**Bias check.** Mean word overlap between questions and their evidence quotes is **0.095**. That is moderate/low, so keyword matching is not trivially favoured.
