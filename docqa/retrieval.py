"""Hybrid retrieval: dense vectors + BM25, fused with (weighted) Reciprocal Rank Fusion across query variants."""
from __future__ import annotations
import math
import time
from collections import Counter, defaultdict
import numpy as np
from .store import Hit
from .text_utils import content_words


class BM25:
    def __init__(self, token_lists: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.N = k1, b, len(token_lists)
        self.dl = [len(t) for t in token_lists]
        self.avgdl = (sum(self.dl) / self.N) if self.N else 1.0
        self.tokset = [set(t) for t in token_lists]
        self.inv: dict[str, list] = defaultdict(list)
        for i, toks in enumerate(token_lists):
            for term, c in Counter(toks).items():
                self.inv[term].append((i, c))

    def idf(self, term: str) -> float:
        n = len(self.inv.get(term, ()))
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, weights: dict) -> dict:
        out: dict[int, float] = defaultdict(float)
        for t, w in weights.items():
            idf = self.idf(t)
            for i, tf in self.inv.get(t, ()):
                out[i] += w * idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return out


def rrf(lists: list, weights: list, k: int = 60) -> dict:
    out: dict[int, float] = defaultdict(float)
    for lst, w in zip(lists, weights):
        for rank, i in enumerate(lst, 1):
            out[i] += w / (k + rank)
    return out


class Retriever:
    def __init__(self, store, embedder, rrf_k: int = 60):
        self.store, self.embedder, self.rrf_k = store, embedder, rrf_k
        self._bm: BM25 | None = None
        self._ver = -1

    def index(self):
        snap = self.store.snapshot()
        if self._bm is None or self._ver != snap.version:
            self._bm = BM25([content_words(f"{t} {h} {x}") for _, t, h, x in snap.meta])
            self._ver = snap.version
        return snap, self._bm

    def idf(self, term: str) -> float:
        return self._bm.idf(term) if self._bm else 1.0

    def retrieve(self, rw, mode: str = "hybrid", n: int = 20):
        """Returns (candidate Hits ordered by fused score, info dict, embedding tokens used)."""
        snap, bm = self.index()
        info = {"embed_ms": 0.0}
        if not snap.ids:
            return [], info, 0
        n = min(n, len(snap.ids))
        vmax, vlists, etok = np.zeros(len(snap.ids), dtype=np.float32), [], 0
        if mode in ("vector", "hybrid"):
            t = time.perf_counter()
            qvecs, etok = self.embedder.embed(rw.variants)
            info["embed_ms"] = round((time.perf_counter() - t) * 1000, 2)
            for qv in qvecs:
                sc = snap.mat @ qv
                vlists.append(np.argsort(-sc)[:n].tolist())
                vmax = np.maximum(vmax, sc)
        blists, b0 = [], {}
        if mode in ("bm25", "hybrid"):
            for i, v in enumerate(rw.variants):
                sc = bm.score({t: 1.0 for t in content_words(v)})
                if i == 0:
                    b0 = sc
                blists.append([j for j, _ in sorted(sc.items(), key=lambda x: -x[1])[:n]])
        lists = vlists + blists
        weights = [1.0 if i % max(1, len(rw.variants)) == 0 else 0.7 for i in range(len(lists))]
        if mode == "hybrid":  # vlists and blists each start with the main variant
            weights = [1.0 if i == 0 else 0.7 for i in range(len(vlists))] + \
                      [1.0 if i == 0 else 0.7 for i in range(len(blists))]
        fused = rrf(lists, weights, self.rrf_k)
        groups = rw.groups()
        hits = []
        for idx, f in sorted(fused.items(), key=lambda x: -x[1])[:n]:
            src, title, heading, text = snap.meta[idx]
            cov = sum(1 for _, g in groups if g & bm.tokset[idx]) / len(groups) if groups else 0.0
            hits.append(Hit(snap.ids[idx], src, heading, text, f, title=title, vec_score=float(vmax[idx]),
                            bm25=float(b0.get(idx, 0.0)), coverage=round(cov, 3), fused=f))
        return hits, info, etok
