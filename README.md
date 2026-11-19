# docqa: multi-user document Q&A with hybrid retrieval, reranking, query rewriting and ranked citations

<!-- after pushing, add the CI badge: ![tests](https://github.com/<you>/<repo>/actions/workflows/ci.yml/badge.svg) -->

ingest → chunk → **rewrite query** → **hybrid search (dense + BM25, RRF)** → **rerank** → grounded answer → **verify & rank citations** → log latency / tokens / cost / quality. Every user gets a private workspace.

```
python docqa_main.py ingest sample_docs/ && python docqa_main.py ask "How quickly are refunds processed?"
python -m docqa.server                          # web UI + API on :8080 (open single-user mode for local dev)
python bench/run_retrieval_bench.py && python bench/make_charts.py     # reproduce the benchmarks
```
Defaults run fully offline (hashing embedder + extractive answerer). For real models: `pip install -r requirements.txt`, `export ANTHROPIC_API_KEY=...`, then `DOCQA_LLM=anthropic DOCQA_EMBEDDER=voyage|sentence-transformers` (switching embedders needs a fresh index). Model prices in `docqa/config.py` are **placeholders**: set them from your provider's current price list.

## Multi-user
Each user has their own SQLite file (index, query log, feedback), uploads folder and quota under `data/users/<id>/`. Isolation is structural: there is no shared table to forget a `WHERE user_id=` on. The embedder and LLM client are shared (stateless); one lock per user, so different users run concurrently.

| Mode | How | Use |
|---|---|---|
| multi-user | set `DOCQA_ADMIN_TOKEN` | production: admin creates users, each gets a personal token |
| shared token | set only `DOCQA_TOKEN` | one shared workspace behind one token |
| open | set neither | local development only (the server prints a warning) |

```
# create users (API or CLI; the token is shown once, only its SHA-256 hash is stored)
curl -s -X POST $URL/api/admin/users -H "X-Admin-Token: $ADMIN" -d '{"name":"Alice"}'
python -m docqa.admin create "Alice" | list | rotate <id> | delete <id>      # delete purges the user's data
```
Users sign in to the web UI by pasting their token. API: `GET /api/me /docs /history /stats`, `POST /api/ask {question, history[]}`, `POST /api/upload?name=`, `POST /api/feedback {query_id, up, comment}`, `DELETE /api/docs?name=` (header `X-Token`). Admin: `GET/POST/DELETE /api/admin/users`, `POST /api/admin/users/rotate` (header `X-Admin-Token`).

Safeguards: per-user rate limit (`DOCQA_RATE_PER_MIN`, 30), failed-auth limit per client address (10/min), per-user storage quota (`DOCQA_USER_QUOTA_MB`, 50), 5 MB upload cap, sanitised filenames and ids (no path traversal), constant-time admin-token compare, strict `Content-Length` validation, a socket timeout for stalled clients (`DOCQA_SOCKET_TIMEOUT`, 15 s), a cap on concurrent connections (`DOCQA_MAX_THREADS`, 64; extra clients get 503), bounded rate-limit tables, and generic client-facing errors (details and an `error_id` go to the server log).

**Client address and proxies.** `X-Forwarded-For` is client-controlled, so it is ignored by default and the failed-auth limit keys on the socket address. Behind a proxy set `DOCQA_TRUST_PROXY`: `fly` uses the `Fly-Client-IP` header (set in `fly.toml`), or an integer N takes the Nth address from the right of `X-Forwarded-For` (N = number of proxies you control). On Cloud Run check what the header looks like in your logs before setting it. Without it every client behind a proxy shares one failed-auth bucket (valid logins are unaffected). Not provided: token expiry, SSO, audit logging, or encryption at rest; terminate TLS at the platform (Fly/Cloud Run do). Upgrading from the single-user version: copy the old `docqa.db` and `queries.jsonl` into `data/users/default/` (schema migrates automatically).

## Retrieval pipeline
| Stage | Options (`DOCQA_*` env or `Config`) | What it does |
|---|---|---|
| Query rewriting | `rules` (default) · `llm` · `none` | Rules: strips filler, resolves follow-ups from chat history ("And what about Orion?", "What about its uptime?"), adds synonym variants. LLM: standalone question + paraphrases (tokens logged and priced). |
| Hybrid search | `hybrid` (default) · `vector` · `bm25` | Dense cosine + in-memory BM25 over title/heading/text, one ranked list per query variant, fused with weighted Reciprocal Rank Fusion (k=60) into a 20-candidate pool. |
| Reranking | `feature` (default) · `cross-encoder` · `llm` · `none` | `feature` (offline): IDF-weighted best-sentence and whole-chunk term coverage (synonyms count), title/heading match, phrase match, plus dense and BM25 scores; **weights are hand-set, not tuned on the benchmark**. `cross-encoder`: sentence-transformers model. `llm`: listwise scoring, tokens priced. |
| Evidence gate | `min_score`, `min_coverage` | If no chunk has enough dense similarity or query-term coverage, the LLM is not called and the answer is "I don't know". |
| Citation ranking | on by default | Each answer sentence is matched to the chunks that support it; **numbers and named entities in the sentence must appear in the chunk**. Verified model citations are kept; wrong ones are dropped and missing ones added. Sources are ranked by how much of the answer they support, with the best evidence sentence quoted. Reports citation precision and unsupported sentences. |

The UI shows the ranked sources with evidence, what the query was rewritten to, and (optionally) the full retrieval trace: per-candidate fused / dense / BM25 / rerank scores.

## Cloud deployment
The same container works anywhere (`docker build -t docqa .`). **Written but not deployed from the authoring sandbox (no network or Docker there); expect small fixes on first run.**
- **Fly.io (recommended; persistent volume):** `ANTHROPIC_API_KEY=... ./deploy/fly.sh my-docqa sin`. It creates the app and a 1 GB volume, sets the admin token as a secret, deploys a single machine and prints the admin token plus the curl command to create the first user. Never scale beyond one machine (SQLite on one volume).
- **Cloud Run (stateless demo):** `./deploy/cloudrun.sh`. Storage is ephemeral, so all users' data is lost on recycle; each new user is seeded with `sample_docs`.

## What is logged per query (per user)
Latency (rewrite / embed / search / rerank / generate / cite / total), tokens (embed, LLM in/out, rewrite+rerank "aux", judge), USD cost, top dense score, groundedness, citation precision, unsupported-sentence flag, abstention, quality flags, optional LLM-judge scores, thumbs feedback with optional comment. Stored in each user's `query_log` table and `queries.jsonl`; summarised in `/api/stats` and the UI.

## Benchmarks
**Setup (synthetic, seeded, offline).** 15 "service guides" with 5 fact-bearing sections each, buried in boilerplate. **Set A**: 75 paraphrased questions (+10 unanswerable). **Set B**: 75 *hard* paraphrases with little word overlap ("purge its audit trail", "reachable"). **Set C**: 30 multi-turn follow-ups ("And what about Fjord?"). Chunking: title-prefixed structure-aware, 220 tokens, top_k=4. Embedder: offline hashing (lexical, **not semantic**); generator: offline extractive. **recall@4** = the answer-bearing chunk (right document and contains the fact) is in the final top 4; **MRR@4** = 1/rank of that chunk. No LLM was called, so no dollar figures.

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

## Results
- **Hybrid + rerank is the best retriever on the two single-turn sets**, and the gap shows where it should: on hard paraphrases (B) it reaches 0.81 recall vs 0.68 (dense) and 0.60 (BM25), and hybrid alone (0.77) beats both of its parts. BM25 wins outright on Set A (1.00) because those questions share rare tokens (the service name) with the text: a reminder that lexical search is a strong baseline, and that the offline dense embedder here is weak. **This does not show BM25 beats a real dense model**; rerun with `DOCQA_EMBEDDER=voyage|sentence-transformers`.
- **Query rewriting is decisive for follow-ups** (C: 0.50 → 1.00 recall, MRR 0.26 → 1.00). Without it "And what about Fjord?" has no topic. It does nothing on B: the hand-written synonym list does not cover those paraphrases, so the gain you would get from an LLM rewriter or a real dense model is *not* measured here.
- **The reranker costs about 2 ms offline** and lifts MRR the most (A: 0.83 → 1.00, B: 0.66 → 0.76). An LLM or cross-encoder reranker will cost far more latency and (for LLM) tokens; the log records both.
- **Citation repair matters only when the citer is sloppy.** With clean provenance it changes nothing (by design); with corrupted citations it restores the right top source and doubles precision. My first version *hurt* clean answers (top-1 0.73) because boilerplate sentences repeated across chunks counted as support; requiring numbers/entities to match and preserving verified citations fixed that.
- Server bugs found in a later review and fixed (each has a regression test in `tests/test_hardening.py`): the failed-auth limiter could be bypassed by sending a rotating `X-Forwarded-For`; `Content-Length: -1` blocked a handler thread and a non-numeric value crashed it; a bad body produced two responses on one connection; stalled clients held threads forever; internal exception text was returned to clients; the user registry shared one SQLite connection across threads without a lock. **Not load-tested**, and the CI workflow has not been run yet.
- Bugs found while building this: the previous version's `/api/docs` response let the stats dict overwrite the document list, so the UI's document list would have stayed empty (fixed, now covered by tests); the earlier benchmark's keyword check could match `[3]` citation markers (fixed; published numbers did not change).

### Caveats (please read)
Synthetic corpus, templated questions, one seed, lexical embedder, extractive generator. The synonym lexicon and some Set B words were written by me, and Set B is only partly outside the lexicon (e.g. "fee" and "purge" are covered), so rewriting is flattered a little there. The reranker weights were fixed beforehand, not tuned. **Real-model paths (Anthropic generation/judge, LLM rewriter and reranker, Voyage, cross-encoder) are written and unit-tested against stubs but were never run against live services.** The offline extractive answerer also misses things an LLM would not (it ignores synonyms, so "reply to urgent tickets" fails against "responds to priority tickets"). Treat the numbers as a harness demonstration; rerun on your own documents with labelled questions (`docqa_main.py eval`, format in `eval_set.jsonl`).

## Real-data evaluation (toolkit included; results not yet run)
Everything above is on synthetic data. `bench/real/` is the toolkit for evaluating on **real documents, real models and questions you have verified**; the full protocol is in [`docs/REAL_EVAL.md`](docs/REAL_EVAL.md).
- `fetch_corpus.py`: pull public pages into a corpus folder (HTML→markdown conversion tested; downloading is not, as the sandbox had no network).
- `gen_questions.py`: LLM-drafted questions and unanswerable probes; every evidence quote must be **verbatim** in the source (hallucinated evidence is rejected) and questions that copy the passage's wording are filtered.
- `review.py`: accept/edit/reject drafts, or write your own paraphrases and follow-ups; quotes are re-verified against the files.
- `run_eval.py` / `lib.py`: runs the stage grid on a **dev/test split**, scores evidence hit@k, MRR, LLM-judged answer correctness (cached), citation top-1/precision, abstention, latency and cost, and writes `report.md/json/png` with **95% bootstrap intervals and paired differences vs the baseline**, plus a question-wording **bias check**. Gold labels are *(file, quote)* rather than chunk ids, so chunking can change without relabelling.

`python bench/real/run_eval.py sample_docs bench/real/example_questions.jsonl --split all` runs the whole flow offline on 13 questions over the 3 sample docs. **That run only proves the tooling works; it is far too small to say anything about retrieval quality.** The first real result will go here once it exists.

## Performance benchmarks (scripts included; record your own results)
- `python bench/perf/scale_bench.py --sizes 1000 10000 50000`: latency per stage, cold-start cost, memory and post-upload stall vs number of chunks (offline, so it isolates this code from model latency).
- `python bench/perf/load_test.py --users 1 10 30 --duration 15`: concurrent users over HTTP (p50/p95/p99, requests/s, 429/503/5xx counts). Add `--url ... --admin-token ...` to test a deployed instance.
Both write JSON to `bench/results/`. They measure speed, not answer quality. Quote results only with the machine, date and dataset size.

## Layout
```
docqa/  config chunking loaders embeddings store retrieval rewriter reranker citations generate quality metrics pipeline
        evaluate cli users workspaces server admin static/index.html
bench/  make_corpus.py run_bench.py run_retrieval_bench.py make_charts.py results/   bench/real/ (real-data eval toolkit)
        bench/perf/ (scale_bench.py, load_test.py)
docs/   charts, REAL_EVAL.md     deploy/ fly.sh cloudrun.sh
tests/  32 tests: chunking, retrieval, BM25/RRF, reranker, rewriter, LLM stubs, citations, isolation, auth, quota, eval tooling,
        server hardening (spoofed headers, malformed bodies, stalled clients, error leakage, connection cap)
.github/workflows/ci.yml   requirements-dev.txt   (run the suite with: pip install -r requirements-dev.txt && python -m pytest -q)
```
Scaling: exact numpy search is fast, but the in-memory BM25 index is the memory and rebuild bottleneck. In a first measurement (`bench/perf/scale_bench.py`, 1-CPU 4 GB sandbox, synthetic text, 768-d vectors) 50k chunks took ~2.4 GB of RAM, ~9 s to build the BM25 index on a cold start, and **every upload made that user's next query wait ~12 s** (the snapshot and BM25 are rebuilt from scratch). Treat ~10k chunks per user as the comfortable limit until that is fixed (incremental BM25 update, or swap in `VectorStore`/`BM25` for FAISS/pgvector/OpenSearch). Re-run the script on your own hardware before quoting any number. One process, one machine: for horizontal scale move per-user stores to Postgres and put a real queue in front of the LLM.
