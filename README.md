# docqa: multi-user document Q&A with hybrid retrieval, reranking, query rewriting and verified citations

<!-- after pushing, add the CI badge: ![tests](https://github.com/<you>/<repo>/actions/workflows/ci.yml/badge.svg) -->

## What this project is

docqa lets people upload documents (PDF, Markdown, text, HTML) and ask questions in plain language. It answers **only from the uploaded documents**, shows which passages support each sentence, and says "I don't know" when the documents do not contain the answer.

How it works, in one line:

```
ingest → chunk → rewrite query → hybrid search (dense + BM25, RRF) → rerank → evidence gate → answer → verify & rank citations → log
```

- **Ingest and chunk.** Files are read (PDFs with `pypdf`), split along headings and sentences into ~220-token chunks with a 40-token sentence overlap, and each chunk is embedded together with its document title and heading.
- **Search two ways.** Every query is run as a dense (vector) search and as a keyword (BM25) search, so both paraphrased and exact-term questions work. The two rankings are merged with Reciprocal Rank Fusion.
- **Rerank and gate.** A reranker re-scores the top 20 candidates. If nothing relevant was found, the language model is not called at all.
- **Answer and verify.** The answer is generated from the top 4 chunks. A citation checker then confirms each sentence against the chunk it cites (numbers and names must match) and fixes wrong or missing citations.
- **Private per user.** Every user gets their own SQLite file, uploads folder and storage quota, so one user's data cannot leak into another's.
- **Measured.** Every query logs latency per stage, tokens, cost and quality signals, and the repository includes a benchmark harness and a real-data evaluation toolkit.

It runs fully offline by default (hashing embedder and extractive answerer). Real models (Voyage or sentence-transformers embeddings, Anthropic generation) are optional.

## Quick start

```
python docqa_main.py ingest sample_docs/ && python docqa_main.py ask "How quickly are refunds processed?"
python -m docqa.server                          # web UI + API on :8080 (open single-user mode for local dev)
python bench/run_retrieval_bench.py && python bench/make_charts.py     # reproduce the benchmarks
python -m pytest -q                              # 32 tests (pip install -r requirements-dev.txt first)
```

For real models: `pip install -r requirements.txt`, `export ANTHROPIC_API_KEY=...`, then `DOCQA_LLM=anthropic DOCQA_EMBEDDER=voyage|sentence-transformers`. The index records which embedder built it (`name:dimension`) and refuses to open with a different one, so switching embedders needs a fresh index. Model prices in `docqa/config.py` are **placeholders**: set them from your provider's current price list.

## How each stage is implemented

| Stage | Module | What it does |
|---|---|---|
| Loading | `loaders.py` | `.txt .md .html .pdf`. PDFs are read with `pypdf` (text layer only, **no OCR**); pages are joined with blank lines. HTML headings are converted to Markdown headings. There is no separate text-cleaning step. |
| Chunking | `chunking.py` | Splits on Markdown headings, then packs sentences up to `chunk_tokens` (220). The last sentences that fit in `chunk_overlap_tokens` (40) are carried into the next chunk. A sentence larger than the budget is hard-split by characters. Each chunk keeps its heading; the text that gets embedded is `Title > Heading` plus the body. The title is the first `#` heading, else the file name. A naive fixed-window chunker (`chunk_strategy="fixed"`) is kept as the benchmark baseline. Token counts are estimated as characters / 4. |
| Embeddings | `embeddings.py` | Default `hashing`: stemmed unigrams and bigrams hashed into a signed 768-d vector with sublinear term frequency, L2-normalised (offline and deterministic, **lexical not semantic**). Optional `sentence-transformers` (`BAAI/bge-small-en-v1.5`) and `voyage` (`voyage-3.5`). All vectors are normalised, so a dot product is cosine similarity. |
| Storage | `store.py` | SQLite per user: `docs` (source, SHA-256, title), `chunks` (text, heading, embedding stored as float32 BLOB), `meta` (embedder guard). Unchanged files are skipped on re-ingest by hash. All vectors are loaded into one numpy matrix (a "snapshot") that is rebuilt after any upload or delete. |
| Dense search | `retrieval.py` | Exact cosine similarity: `matrix @ query_vector`, top-n by sort. |
| Keyword search | `retrieval.py` | Own in-memory BM25 (k1=1.5, b=0.75) over title + heading + text, with stemming and stop-word removal. Rebuilt whenever the snapshot changes. |
| Fusion | `retrieval.py` | Weighted Reciprocal Rank Fusion, k=60: one dense and one BM25 list per query variant; the main variant has weight 1.0, extra variants 0.7. Output: a pool of 20 candidates. |

### Retrieval pipeline options

| Stage | Options (`DOCQA_*` env or `Config`) | What it does |
|---|---|---|
| Query rewriting | `rules` (default) · `llm` · `none` | Rules: strips filler ("can you tell me…"), resolves follow-ups from the **previous turn** ("And what about Orion?", "What about its uptime?") using capitalised words as entities, and adds a synonym-expanded variant from a small hand-written list (~20 groups). LLM: standalone question + paraphrases; falls back safely if the reply is not valid JSON. |
| Hybrid search | `hybrid` (default) · `vector` · `bm25` | See the table above. |
| Reranking | `feature` (default) · `cross-encoder` · `llm` · `none` | `feature` (offline): IDF-weighted best-sentence coverage 0.35, whole-chunk coverage 0.20, BM25 0.15, dense 0.15, title/heading match 0.10, bigram phrase match 0.05. **Weights are hand-set, not tuned.** `cross-encoder`: sentence-transformers model. `llm`: listwise scoring, tokens priced. |
| Evidence gate | `min_score` (0.05), `min_coverage` (0.5) | A chunk counts as evidence if its dense similarity is at least `min_score`, or (outside vector-only mode) it contains at least `min_coverage` of the query terms. If no top chunk qualifies, the LLM is not called and the answer is "I don't know". **0.05 suits the hashing embedder; recalibrate it for real embedders** (see Known limitations). |
| Answer | `extractive` (default) · `anthropic` | Extractive: returns the two best-matching sentences with citations and abstains if a capitalised entity in the question never appears in the context (cannot invent text, cannot synthesise either). Anthropic: answers from the numbered passages only, temperature 0, inline `[n]` citations. |
| Citation ranking | on by default | Each answer sentence must be supported (≥60% of its content words) by a chunk sentence or adjacent pair, with title and heading as context. **Numbers and capitalised names in the sentence must appear in the chunk.** Verified model citations are kept, wrong ones dropped, missing ones added; sources are ranked by how much of the answer they support, with the best evidence sentence quoted. Reports citation precision and unsupported sentences. |

### Main defaults (`docqa/config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `chunk_tokens` / `chunk_overlap_tokens` | 220 / 40 | Target chunk size and sentence overlap (estimated tokens) |
| `top_k` | 4 | Chunks passed to the answerer |
| `candidates` | 20 | Pool size passed to the reranker |
| `rrf_k` | 60 | Reciprocal Rank Fusion constant |
| `min_score` / `min_coverage` | 0.05 / 0.5 | Evidence gate |
| `DOCQA_EMBEDDER` | `hashing` | `hashing` · `sentence-transformers` · `voyage` |
| `DOCQA_LLM` | `extractive` | `extractive` · `anthropic` |
| `DOCQA_RETRIEVAL` / `DOCQA_RERANKER` / `DOCQA_REWRITER` | `hybrid` / `feature` / `rules` | Pipeline stages |

The UI shows the ranked sources with evidence, what the query was rewritten to, and (optionally) the full retrieval trace: per-candidate fused / dense / BM25 / rerank scores.

## Multi-user
Each user has their own SQLite file (index, query log, feedback), uploads folder and quota under `data/users/<id>/`. Isolation is structural: there is no shared table to forget a `WHERE user_id=` on. User ids are validated against a strict pattern (no path traversal). The embedder and LLM client are shared (stateless); there is one lock per user, so different users run concurrently, and idle workspaces are evicted least-recently-used beyond 32 open.

| Mode | How | Use |
|---|---|---|
| multi-user | set `DOCQA_ADMIN_TOKEN` | production: admin creates users, each gets a personal token |
| shared token | set only `DOCQA_TOKEN` | one shared workspace behind one token |
| open | set neither | local development only (the server prints a warning) |


Tokens are `dq_` plus 192 random bits. Users sign in to the web UI by pasting their token. API: `GET /api/me /docs /history /stats`, `POST /api/ask {question, history[]}`, `POST /api/upload?name=`, `POST /api/feedback {query_id, up, comment}`, `DELETE /api/docs?name=` (header `X-Token`). Admin: `GET/POST/DELETE /api/admin/users`, `POST /api/admin/users/rotate` (header `X-Admin-Token`).

Safeguards: per-user rate limit (`DOCQA_RATE_PER_MIN`, 30), failed-auth limit per client address (10/min), per-user storage quota (`DOCQA_USER_QUOTA_MB`, 50), 5 MB upload cap, sanitised filenames and ids, constant-time admin-token compare, strict `Content-Length` validation, a socket timeout for stalled clients (`DOCQA_SOCKET_TIMEOUT`, 15 s), a cap on concurrent connections (`DOCQA_MAX_THREADS`, 64; extra clients get 503), rate-limit tables capped at 10,000 keys, and generic client-facing errors (details and an `error_id` go to the server log).

**Client address and proxies.** `X-Forwarded-For` is client-controlled, so it is ignored by default and the failed-auth limit keys on the socket address. Behind a proxy set `DOCQA_TRUST_PROXY`: `fly` uses the `Fly-Client-IP` header (set in `fly.toml`), or an integer N takes the Nth address from the right of `X-Forwarded-For` (N = number of proxies you control). On Cloud Run check what the header looks like in your logs before setting it. Without it every client behind a proxy shares one failed-auth bucket (valid logins are unaffected). Not provided: token expiry, SSO, audit logging, or encryption at rest; terminate TLS at the platform (Fly/Cloud Run do). Upgrading from the single-user version: copy the old `docqa.db` and `queries.jsonl` into `data/users/default/` (schema migrates automatically).

## Benchmarks (synthetic)
**Setup (seeded, offline).** 15 "service guides" with 5 fact-bearing sections each, buried in boilerplate. **Set A**: 75 paraphrased questions (+10 unanswerable). **Set B**: 75 *hard* paraphrases with little word overlap ("purge its audit trail", "reachable"). **Set C**: 30 multi-turn follow-ups ("And what about Fjord?"). Chunking: title-prefixed structure-aware, 220 tokens, top_k=4. Embedder: offline hashing (lexical, **not semantic**); generator: offline extractive. **recall@4** = the answer-bearing chunk (right document and contains the fact) is in the final top 4; **MRR@4** = 1/rank of that chunk. No LLM was called, so no dollar figures. *These numbers were re-run from the repository on 2026-12-29 and match the tables below.*

### 1. Retrieval ablation (recall@4 / MRR@4)
| Configuration | A: paraphrased | B: hard paraphrases | C: follow-ups | p50 latency (A) |
|---|---|---|---|---|
| vector | 0.77 / 0.66 | 0.68 / 0.56 | 0.50 / 0.26 | 1.1 ms |
| BM25 | 1.00 / 1.00 | 0.60 / 0.57 | 0.47 / 0.26 | 0.4 ms |
| hybrid (RRF) | 0.93 / 0.83 | 0.77 / 0.66 | 0.50 / 0.27 | 1.1 ms |
| hybrid + rerank | **1.00 / 1.00** | **0.81 / 0.76** | 0.53 / 0.31 | 3.4 ms |
| vector + rewrite | 0.77 / 0.65 | 0.65 / 0.53 | 0.80 / 0.64 | 1.2 ms |
| hybrid + rerank + rewrite | **1.00 / 1.00** | **0.81 / 0.76** | **1.00 / 1.00** | 3.5 ms |

![Retrieval ablation](docs/retrieval_ablation.png)

### 2. Citation ranking and repair (Set A; Set C in `bench/results/retrieval.json`)
The extractive answerer knows exactly where each sentence came from, so its own citations are already right. To test repair, two **simulated** sloppy citers (same answers, corrupted citations; *not a real LLM*) are added.
| Scenario | Citations | Top citation is the answer chunk | Cited chunks that are answer chunks |
|---|---|---|---|
| clean | raw | 1.00 | 0.50 |
| clean | ranked + repaired | 1.00 | 0.50 |
| cite-all | raw | 1.00 | 0.25 |
| cite-all | ranked + repaired | 1.00 | 0.50 |
| off-by-one | raw | 0.00 | 0.03 |
| off-by-one | ranked + repaired | **1.00** | **0.50** |

![Citations](docs/citations.png)
(The 0.50 ceiling is the metric: each extractive answer also quotes a second, correctly cited but non-answer sentence.)

### 3. Earlier benchmarks (vector-only baseline, unchanged)
Chunking (k=4): title-prefixed structure-aware chunks match naive windows at ~41% fewer prompt tokens (recall 0.77 vs 0.73 at 220 tokens, 507 vs 863 tokens). top_k sweep: 0.57 / 0.71 / 0.77 / 0.93 recall at k = 1 / 2 / 4 / 8 for 127 / 254 / 507 / 1012 context tokens. Full tables and charts: `bench/results/results.json`, `docs/chunking_recall.png`, `docs/recall_vs_tokens.png`, `docs/topk_sweep.png`.

### What the synthetic results show
- **Hybrid + rerank is the best retriever on the two single-turn sets**, and the gap shows where it should: on hard paraphrases (B) it reaches 0.81 recall vs 0.68 (dense) and 0.60 (BM25), and hybrid alone (0.77) beats both of its parts. BM25 wins outright on Set A (1.00) because those questions share rare tokens (the service name) with the text: lexical search is a strong baseline, and the offline dense embedder is weak. **This does not show BM25 beats a real dense model.**
- **Query rewriting is decisive for follow-ups** (C: 0.50 → 1.00 recall, MRR 0.26 → 1.00). Without it "And what about Fjord?" has no topic. It does nothing on B: the hand-written synonym list does not cover those paraphrases.
- **The reranker costs about 2 ms offline** and lifts MRR the most on these sets (A: 0.83 → 1.00, B: 0.66 → 0.76).
- **Citation repair matters only when the citer is sloppy.** With clean provenance it changes nothing (by design); with corrupted citations it restores the right top source and doubles precision. My first version *hurt* clean answers (top-1 0.73) because boilerplate sentences repeated across chunks counted as support; requiring numbers/entities to match and preserving verified citations fixed that.
- Server bugs found in review and fixed (each has a regression test in `tests/test_hardening.py`): the failed-auth limiter could be bypassed by sending a rotating `X-Forwarded-For`; `Content-Length: -1` blocked a handler thread and a non-numeric value crashed it; a bad body produced two responses on one connection; stalled clients held threads forever; internal exception text was returned to clients; the user registry shared one SQLite connection across threads without a lock.
- Other bugs found while building: `/api/docs` let the stats dict overwrite the document list (fixed, covered by tests); the earlier benchmark's keyword check could match `[3]` citation markers (fixed; published numbers did not change).

## Real-data evaluation

The toolkit in `bench/real/` evaluates on real documents with questions you have verified; the protocol is in [`docs/REAL_EVAL.md`](docs/REAL_EVAL.md). Gold labels are *(file, quote)* pairs rather than chunk ids, so chunking can change without relabelling. Reports include 95% bootstrap intervals, paired differences against a baseline, a dev/test split and a question-wording bias check.

**First real run (small).** Two real PDFs (chemistry and polity notes; text in `extracted/`), **9 questions** (4 factoid, 3 paraphrase, 2 multi-chunk; no unanswerable or follow-up questions), embedder `BAAI/bge-small-en-v1.5`, extractive generator, correctness scored by an offline word-match proxy. Reports: `eval_all/report.md` (all 9) and `eval_dev/report.md` (3 dev questions).

| config (all 9 questions) | evidence hit@4 | MRR | citation top-1 | p50 latency |
|---|---|---|---|---|
| vector | 0.89 [0.67, 1.00] | 0.78 | 0.89 | 28 ms |
| BM25 | 0.67 [0.33, 1.00] | 0.67 | 0.67 | 3 ms |
| hybrid | 0.89 [0.67, 1.00] | 0.89 | 0.89 | 28 ms |
| hybrid + rerank | 0.89 [0.67, 1.00] | 0.83 | 0.89 | 37 ms |
| hybrid + rerank + rewrite | 0.89 [0.67, 1.00] | 0.83 | 0.89 | 45 ms |

**How to read this.** With 9 questions the intervals are wide, and the paired differences against `vector` all include 0 (BM25: -0.22 [-0.56, 0.00]). So this run does **not** show that hybrid, reranking or rewriting beats vector search on real documents. The one pattern consistent with theory: BM25 alone is weakest on paraphrased questions (hit rate 0.33 vs 1.00 for vector and hybrid). Rewriting could not show a benefit because the set has no follow-up questions, and abstention is untested because it has no unanswerable questions. The next step is a set of roughly 60 or more questions that includes both.

## Known limitations
- **PDFs:** only the text layer is extracted (`pypdf`), with no OCR and no cleaning. Scanned pages return no text, and a document that produces zero chunks is skipped without an error.
- **Structure-aware chunking** only uses Markdown headings. A PDF or plain text file is one section, and its "title" is the file name. Token counts are estimates (characters / 4).
- **Default embedder is lexical.** The "dense" half of the synthetic benchmark is the hashing embedder; semantic behaviour on real text was only checked in the 9-question run above.
- **Evidence gate:** `min_score=0.05` was chosen for the hashing embedder. Real embedders usually give unrelated text a higher cosine similarity, so the dense part of the gate would rarely trigger. Recalibrate it on unanswerable questions before relying on abstention.
- **Query rewriter (rules):** looks only at the previous turn, finds entities by capitalisation, is English-only, and its synonym list is small and hand-written.
- **Reranker weights** are hand-set. On the 9-question real run it did not improve MRR (0.89 → 0.83, within noise).
- **Citation checking is lexical** (word overlap plus numbers and capitalised names), not entailment, so it can miss negations or lowercase entities.
- **Abstention detection** in `quality.py` is a string match ("I don't know", "cannot find", "not contain").
- **Scaling:** after every upload the vector snapshot and BM25 index are rebuilt from scratch (see Scaling below).
- **Not verified:** the real-model paths (Anthropic generation, judge, LLM rewriter and reranker, Voyage, cross-encoder reranker) are unit-tested against stubs but have not been run against live services; the server has not been load-tested; the CI workflow has not been run.

## Cloud deployment
The same container works anywhere (`docker build -t docqa .`). **Written but not deployed from the authoring sandbox (no network or Docker there); expect small fixes on first run.**
- **Fly.io (recommended; persistent volume):** `ANTHROPIC_API_KEY=... ./deploy/fly.sh my-docqa sin`. It creates the app and a 1 GB volume, sets the admin token as a secret, deploys a single machine and prints the admin token plus the curl command to create the first user. Never scale beyond one machine (SQLite on one volume).
- **Cloud Run (stateless demo):** `./deploy/cloudrun.sh`. Storage is ephemeral, so all users' data is lost on recycle; each new user is seeded with `sample_docs`.

## What is logged per query (per user)
Latency (rewrite / embed / search / rerank / generate / cite / total), tokens (embed, LLM in/out, rewrite+rerank "aux", judge), USD cost, top dense score, groundedness (lexical overlap with the retrieved text), citation precision, unsupported-sentence flag, abstention, quality flags, optional LLM-judge scores (Anthropic backend only), thumbs feedback with optional comment. Stored in each user's `query_log` table and `queries.jsonl`; summarised in `/api/stats` and the UI.

## Performance benchmarks (scripts included; record your own results)
- `python bench/perf/scale_bench.py --sizes 1000 10000 50000`: latency per stage, cold-start cost, memory and post-upload stall vs number of chunks (offline, so it isolates this code from model latency).
- `python bench/perf/load_test.py --users 1 10 30 --duration 15`: concurrent users over HTTP (p50/p95/p99, requests/s, 429/503/5xx counts). Add `--url ... --admin-token ...` to test a deployed instance.
Both write JSON to `bench/results/`. They measure speed, not answer quality. Quote results only with the machine, date and dataset size.

## Layout


## Scaling
Exact numpy search is fast, but the in-memory BM25 index is the memory and rebuild bottleneck. In a first measurement (`bench/perf/scale_bench.py`, 1-CPU 4 GB sandbox, synthetic text, 768-d vectors) 50k chunks took ~2.4 GB of RAM, ~9 s to build the BM25 index on a cold start, and **every upload made that user's next query wait ~12 s** (the snapshot and BM25 are rebuilt from scratch). Treat ~10k chunks per user as the comfortable limit until that is fixed (incremental BM25 update, or swap in `VectorStore`/`BM25` for FAISS/pgvector/OpenSearch). Re-run the script on your own hardware before quoting any number. One process, one machine: for horizontal scale move per-user stores to Postgres and put a real queue in front of the LLM.
