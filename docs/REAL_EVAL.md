# Running a real-data evaluation

Goal: replace the synthetic benchmark numbers with results on real documents, real models and questions you have checked yourself. Budget: roughly half a day, plus a few dollars of API calls.

## 0. Decide what you can claim
With ~60 questions, a 95% interval on a hit rate near 50% is about ±13 points, and about ±9 near 80%. Differences between configs smaller than that are noise. The report prints bootstrap intervals and **paired** differences vs the baseline for exactly this reason; only call a difference real when its paired interval excludes 0.

## 1. Pick a corpus (30–100 pages is plenty)
Your own documents (best), or public pages: `python bench/real/fetch_corpus.py bench/real/urls.example.txt corpus/` (starter list is Python tutorial pages; check URLs load and respect site terms). Anything `.txt .md .html .pdf` in a folder works. Avoid documents the LLM has likely memorised verbatim if you want to test grounding rather than recall.

## 2. Build the question set (target ~60)
| Type | Count | How |
|---|---|---|
| factoid | ~20 | LLM-drafted, human-reviewed |
| paraphrase | ~20 | **hand-written** (different wording than the document) |
| multi-chunk | ~5 | hand-written, evidence from 2+ places |
| followup | ~5 | hand-written with a `history` turn |
| unanswerable | ~10 | plausible questions the corpus does not answer |

```
export ANTHROPIC_API_KEY=...
python bench/real/gen_questions.py corpus/ candidates.jsonl --n 40 --unanswerable 12   # drafts, rejects fake quotes & copied wording
python bench/real/review.py corpus/ candidates.jsonl questions.jsonl                  # you accept/edit/reject each
python bench/real/review.py corpus/ --add questions.jsonl                             # write your own paraphrases/follow-ups
```
Every evidence quote is re-verified against the real file. Gold labels are *(file, quote)*, not chunk ids, so you can change chunking without relabelling. **Do not skip the review**: draft questions can be ambiguous or wrong, and the evidence check cannot catch that. Each question is assigned to a `dev` or `test` split by hashing its id.

## 3. Run
```
python bench/real/run_eval.py corpus/ questions.jsonl --split dev --estimate        # how many LLM calls?
python bench/real/run_eval.py corpus/ questions.jsonl --split dev                   # offline sanity run (no keys)
python bench/real/run_eval.py corpus/ questions.jsonl --split dev \
    --embedder voyage --llm anthropic --judge --out eval_dev                          # the real run
```
`--embedder sentence-transformers` is a free local alternative to Voyage. `--grid grid.json` lets you test other stage combinations (e.g. `"reranker": "llm"` or `"cross-encoder"`, `"rewriter": "llm"`). Judge verdicts are cached in `<out>_judge_cache.json`, so reruns are free. Output: `report.md`, `report.json`, `report.png`.

## 4. Discipline
- Tune (reranker weights, `min_score`, chunk size, top_k) on **dev only**. Then run `--split test` **once** and report that.
- Read 15–20 individual failures in `report.json` before believing any aggregate; most surprises are labelling errors or a retrieval bug.
- Check the **bias check** line: if question/evidence word overlap is above ~0.45, keyword search is being flattered; add hand-written paraphrases.
- Report the model names, the date, the question counts and the intervals. State plainly what you did not test.

## 5. What to put in the README afterwards
One table (config × evidence hit, answer correct, citation top-1, latency, $/query, with intervals), one chart (`report.png`), the question mix, and three honest sentences: what improved significantly, what did not, and one failure case you investigated.
