"""Retrieval ablation (offline, reproducible):  python bench/run_retrieval_bench.py
Set A: 75 paraphrased single-turn questions (+10 unanswerable).  Set B: 75 HARD paraphrases (little word overlap).  Set C: 30 multi-turn follow-ups ("And what about Orion?").
Chunking fixed at structure+title/220, top_k=4. Embedder: hashing (lexical). Generator: extractive.
Metrics: recall@4 = the answer-bearing chunk (right doc AND contains the fact) is in the final top 4;
MRR@4 = 1/rank of that chunk; answer recall; citation quality (is the top-ranked / every cited chunk the gold one?)."""
import json, os, re, statistics as st, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docqa import DocQA, Config
from docqa.generate import ExtractiveLLM
from docqa.text_utils import words
from make_corpus import main as make_corpus

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
make_corpus(CORPUS)
load = lambda f: [json.loads(l) for l in open(os.path.join(CORPUS, f)) if l.strip()]
SET_A, SET_B, SET_C = load("questions.jsonl"), load("questions_hard.jsonl"), load("questions_followup.jsonl")

CONFIGS = [  # name, retrieval, reranker, rewriter
    ("vector", "vector", "none", "none"),
    ("bm25", "bm25", "none", "none"),
    ("hybrid (RRF)", "hybrid", "none", "none"),
    ("hybrid + rerank", "hybrid", "feature", "none"),
    ("vector + rewrite", "vector", "none", "rules"),
    ("hybrid + rerank + rewrite", "hybrid", "feature", "rules"),
]


def gold(h, c):
    return c["expected_source"] in h["source"] and c["keywords"][0] in words(h["text"])


class NoisyCiter(ExtractiveLLM):
    """SIMULATED sloppy citer: same answer text, but citations corrupted the way weak LLMs do. Not a real LLM."""
    def __init__(self, mode): self.mode = mode

    def generate(self, question, hits, max_tokens=500):
        a = super().generate(question, hits, max_tokens)
        n = len(hits)
        if self.mode == "cite_all":       # over-cites: every sentence gets every retrieved passage
            fix = lambda m: "".join(f"[{i}]" for i in range(1, n + 1))
        else:                             # off_by_one: numbering slips by one
            fix = lambda m: f"[{int(m.group(1)) % n + 1}]"
        if "[" in a.text:
            if self.mode == "cite_all":
                a.text = re.sub(r"(?:\[\d+\])+", lambda m: fix(m), a.text)
            else:
                a.text = re.sub(r"\[(\d+)\]", fix, a.text)
        return a


def run(cases, retrieval, reranker, rewriter, rank_citations=True, llm=None):
    d = tempfile.mkdtemp()
    qa = DocQA(Config(db_path=f"{d}/b.db", jsonl_log=None, retrieval=retrieval, reranker=reranker,
                      rewriter=rewriter, rank_citations=rank_citations), llm=llm)
    qa.ingest(os.path.join(CORPUS, "docs"))
    rec, mrr, ans, top1, prec, lat, abst, n_un = [], [], [], [], [], [], [], 0
    for c in cases:
        r = qa.ask(c["question"], c.get("history"))
        lat.append(r["latency_ms"]["total"])
        if c["expected_source"] == "NONE":
            n_un += 1; abst.append(r["quality"]["abstained"]); continue
        ranks = [i for i, h in enumerate(r["retrieved"], 1) if gold(h, c)]
        rec.append(bool(ranks)); mrr.append(1 / ranks[0] if ranks else 0.0)
        ans.append(c["keywords"][0] in words(re.sub(r"\[\d+\]", "", r["answer"])))
        by_id = {h["chunk_id"]: h for h in r["retrieved"]}
        if rank_citations:
            cited = [by_id[x["chunk_id"]] for x in sorted(r["citations"], key=lambda x: x["rank"])]
        else:  # raw model citations in order of first appearance
            order = []
            for n in re.findall(r"\[(\d+)\]", r["answer"]):
                if 1 <= int(n) <= len(r["retrieved"]) and int(n) not in order:
                    order.append(int(n))
            cited = [r["retrieved"][n - 1] for n in order]
        if cited:
            top1.append(gold(cited[0], c)); prec.append(sum(gold(h, c) for h in cited) / len(cited))
        else:
            top1.append(False); prec.append(0.0)
    m = lambda v: round(st.mean(v), 3) if v else None
    return {"recall": m(rec), "mrr": m(mrr), "answer_recall": m(ans), "cite_top1": m(top1), "cite_precision": m(prec),
            "abstain": m(abst), "p50_ms": round(sorted(lat)[len(lat) // 2], 2), "n": len(rec)}


out = {"ablation": {}, "citations": {}}
for name, ret, rer, rew in CONFIGS:
    out["ablation"][name] = {"A": run(SET_A, ret, rer, rew), "B": run(SET_B, ret, rer, rew), "C": run(SET_C, ret, rer, rew)}
    print(name, {k: (v["recall"], v["mrr"]) for k, v in out["ablation"][name].items()}, flush=True)
for scen, mk in [("clean (extractive provenance)", lambda: None), ("sloppy: cite-all", lambda: NoisyCiter("cite_all")),
                 ("sloppy: off-by-one", lambda: NoisyCiter("off_by_one"))]:
    for label, flag in [("raw", False), ("ranked+repaired", True)]:
        out["citations"][f"{scen} | {label}"] = {"A": run(SET_A, "hybrid", "feature", "rules", flag, mk()),
                                                 "C": run(SET_C, "hybrid", "feature", "rules", flag, mk())}
        v = out["citations"][f"{scen} | {label}"]
        print(scen, label, {k: (x["cite_top1"], x["cite_precision"]) for k, x in v.items()}, flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "retrieval.json"), "w"), indent=1)
