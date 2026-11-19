"""Benchmarks (offline, reproducible):  python bench/run_bench.py
A) chunking strategy x size   (fixed windows vs structure-aware + overlap), top_k=4
B) top_k sweep                 (1,2,4,8) with structure-aware 220-token chunks
Embedder: hashing (lexical). Generator: extractive."""
import json, os, re, sys, tempfile, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docqa import DocQA, Config
from docqa.text_utils import words, est_tokens
from make_corpus import main as make_corpus

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
make_corpus(CORPUS)
CASES = [json.loads(l) for l in open(os.path.join(CORPUS, "questions.jsonl"))]


def run(label, **kw):
    d = tempfile.mkdtemp()
    cfg = Config(db_path=f"{d}/b.db", jsonl_log=None, retrieval="vector", reranker="none",
                 rewriter="none", rank_citations=False, **kw)   # v1 baseline: dense retrieval only
    qa = DocQA(cfg)
    qa.ingest(os.path.join(CORPUS, "docs"))
    n_chunks = qa.store.stats()["chunks"]
    hit = ctx = ans_ok = abst_ok = n_ans = n_un = 0
    lat, ctx_tok, ground = [], [], []
    for c in CASES:
        r = qa.ask(c["question"])
        lat.append(r["latency_ms"]["total"])
        if c["expected_source"] == "NONE":
            n_un += 1
            abst_ok += r["quality"]["abstained"]
            continue
        n_ans += 1
        qv, _ = qa.embedder.embed([c["question"]])
        hits = [h for h in qa.store.search(qv[0], cfg.top_k) if h.score >= cfg.min_score]
        ctx_tok.append(sum(est_tokens(h.text) for h in hits))
        kw_ = c["keywords"][0]
        hit += any(c["expected_source"] in h.doc_source for h in hits)
        # context recall: the answer-bearing chunk (right doc AND contains the fact) was retrieved
        ctx += any(c["expected_source"] in h.doc_source and kw_ in words(h.text) for h in hits)
        ans_ok += kw_ in words(re.sub(r"\[\d+\]", "", r["answer"]))  # ignore [n] markers
        if r["quality"]["groundedness"] is not None:
            ground.append(r["quality"]["groundedness"])
    res = {"label": label, "chunks": n_chunks, "doc_hit": hit / n_ans, "context_recall": ctx / n_ans,
           "answer_recall": ans_ok / n_ans, "correct_abstain": abst_ok / n_un,
           "avg_context_tokens": st.mean(ctx_tok), "p50_ms": sorted(lat)[len(lat) // 2],
           "groundedness": st.mean(ground)}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    return res


VARIANTS = [("fixed", "fixed", False), ("structure", "structure", False), ("structure+title", "structure", True)]
A = [run(f"{name}-{size}", chunk_strategy=strat, chunk_tokens=size, chunk_title=title,
         chunk_overlap_tokens=0 if strat == "fixed" else max(10, size // 5), top_k=4)
     for size in (100, 220, 400) for name, strat, title in VARIANTS]
B = [run(f"k={k}", top_k=k) for k in (1, 2, 4, 8)]
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump({"chunking": A, "top_k": B, "n_answerable": sum(c["expected_source"] != "NONE" for c in CASES),
           "n_unanswerable": sum(c["expected_source"] == "NONE" for c in CASES)},
          open(os.path.join(HERE, "results", "results.json"), "w"), indent=1)
