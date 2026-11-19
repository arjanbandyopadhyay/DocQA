"""Rerankers re-score the fused candidate pool. Each returns (hits sorted best-first, in_tokens, out_tokens).
- FeatureReranker (offline): IDF-weighted best-sentence coverage, whole-chunk coverage, title/heading match,
  phrase match, plus the dense and BM25 scores. Weights are hand-set, NOT tuned on the benchmark.
- CrossEncoderReranker: sentence-transformers cross-encoder (pip install sentence-transformers).
- LLMReranker: listwise scoring with the LLM; token usage is logged and priced."""
from __future__ import annotations
import json
import math
from .text_utils import content_words, sentences


class FeatureReranker:
    name = "feature"
    W = dict(best_sentence=0.35, coverage=0.20, bm25=0.15, vector=0.15, heading=0.10, phrase=0.05)

    def rerank(self, rw, hits, idf):
        groups = rw.groups()
        if not hits:
            return hits, 0, 0
        if not groups:
            for h in hits:
                h.rerank = h.score = h.fused
            return hits, 0, 0
        w = [idf(p) for p, _ in groups]
        total = sum(w) or 1.0
        cov = lambda toks: sum(wi for wi, (_, g) in zip(w, groups) if g & toks) / total
        q_seq = [p for p, _ in groups]
        q_bi = set(zip(q_seq, q_seq[1:]))
        vmax = max(max(h.vec_score for h in hits), 1e-9)
        bmax = max(max(h.bm25 for h in hits), 1e-9)
        for h in hits:
            th = set(content_words(f"{h.title} {h.heading}"))
            sets = [set(content_words(s)) for s in sentences(h.text)] or [set()]
            wins = sets + [a | b for a, b in zip(sets, sets[1:])]
            best = max(cov(s | th) for s in wins)
            seq = content_words(h.text)
            phrase = len(q_bi & set(zip(seq, seq[1:]))) / len(q_bi) if q_bi else 0.0
            f = dict(best_sentence=best, coverage=cov(set(seq) | th), bm25=h.bm25 / bmax,
                     vector=max(h.vec_score, 0) / vmax, heading=cov(th), phrase=phrase)
            h.rerank = h.score = round(sum(self.W[k] * v for k, v in f.items()), 4)
        return sorted(hits, key=lambda h: -h.rerank), 0, 0


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model)

    def rerank(self, rw, hits, idf):
        if not hits:
            return hits, 0, 0
        raw = self.model.predict([(rw.standalone, f"{h.title} {h.heading}. {h.text}") for h in hits])
        for h, s in zip(hits, raw):
            h.rerank = h.score = round(1 / (1 + math.exp(-float(s))), 4)
        return sorted(hits, key=lambda h: -h.rerank), 0, 0


class LLMReranker:
    name = "llm"
    SYSTEM = ("You judge how well each numbered passage helps answer the question. Score each 0-10 (10 = contains "
              'the answer, 0 = irrelevant). Reply ONLY with JSON: {"scores": {"1": 7, "2": 0, ...}}')

    def __init__(self, llm):
        if not hasattr(llm, "complete"):
            raise ValueError("reranker='llm' needs llm='anthropic'")
        self.llm = llm

    def rerank(self, rw, hits, idf):
        if not hits:
            return hits, 0, 0
        body = "\n\n".join(f"[{i}] {h.title} > {h.heading}\n{h.text[:700]}" for i, h in enumerate(hits, 1))
        text, tin, tout = self.llm.complete(self.SYSTEM, f"Question: {rw.standalone}\n\nPassages:\n{body}", 300)
        try:
            sc = json.loads(text[text.index("{"): text.rindex("}") + 1])["scores"]
            for i, h in enumerate(hits, 1):
                h.rerank = h.score = round(float(sc.get(str(i), 0)) / 10, 4)
        except Exception:  # keep the fused order if the model's reply is unusable
            for h in hits:
                h.rerank = None
            return hits, tin, tout
        return sorted(hits, key=lambda h: (-h.rerank, -h.fused)), tin, tout


def make_reranker(name: str, llm):
    return {"none": lambda: None, "feature": lambda: FeatureReranker(),
            "cross-encoder": lambda: CrossEncoderReranker(), "llm": lambda: LLMReranker(llm)}[name]()
