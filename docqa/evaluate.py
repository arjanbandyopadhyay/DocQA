"""Offline evaluation against a labelled JSONL set.
Each line: {"question": "...", "expected_source": "refunds.md", "keywords": ["30 days","receipt"]}
Metrics: retrieval hit@k + MRR (did the right doc come back?), answer keyword recall, groundedness, abstain rate."""
from __future__ import annotations
import json
import re
import statistics as st
from .pipeline import DocQA
from .text_utils import words


def run_eval(qa: DocQA, path: str) -> dict:
    cases = [json.loads(l) for l in open(path) if l.strip()]
    hit, rr, kw, gr, lat, cost, abst = [], [], [], [], [], [], []
    failures = []
    for c in cases:
        r = qa.ask(c["question"])
        srcs = [x["source"] for x in r["retrieved"]]
        rank = next((i for i, s in enumerate(srcs, 1) if c["expected_source"] in s), None)
        hit.append(rank is not None)
        rr.append(1 / rank if rank else 0.0)
        ans = " ".join(words(re.sub(r"\[\d+\]", "", r["answer"])))
        kws = c.get("keywords", [])
        k = sum(" ".join(words(x)) in ans for x in kws) / len(kws) if kws else None
        if k is not None:
            kw.append(k)
        if r["quality"]["groundedness"] is not None:
            gr.append(r["quality"]["groundedness"])
        lat.append(r["latency_ms"]["total"])
        cost.append(r["cost"]["usd"])
        abst.append(r["quality"]["abstained"])
        if rank is None or (k is not None and k < 1):
            failures.append({"q": c["question"], "rank": rank, "kw_recall": k, "answer": r["answer"][:160]})
    m = lambda v: round(st.mean(v), 3) if v else None
    return {"n": len(cases), f"hit@{qa.cfg.top_k}": m(hit), "mrr": m(rr), "keyword_recall": m(kw),
            "avg_groundedness": m(gr), "abstain_rate": m(abst), "avg_latency_ms": m(lat),
            "total_cost_usd": round(sum(cost), 5), "failures": failures}
