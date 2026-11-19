from __future__ import annotations
import hashlib
import random
import time
from pathlib import Path
from .chunking import chunk_text, doc_title, fixed_chunks
from .citations import rank_citations
from .config import Config
from .embeddings import make_embedder
from .generate import NO_ANSWER, Answer, make_llm
from .loaders import SUPPORTED, load
from .metrics import QueryLog, Timer
from .quality import score
from .reranker import make_reranker
from .retrieval import Retriever
from .rewriter import make_rewriter
from .store import VectorStore


class DocQA:
    """One index. Multi-user deployments create one DocQA per user (own DB file) and share the embedder/LLM."""

    def __init__(self, cfg: Config | None = None, embedder=None, llm=None):
        self.cfg = cfg or Config()
        self.embedder = embedder or make_embedder(self.cfg.embedder)
        self.store = VectorStore(self.cfg.db_path)
        self.store.check_embedder(self.embedder.name, self.embedder.dim)
        self.llm = llm or make_llm(self.cfg.llm, self.cfg.llm_model)
        self.log = QueryLog(self.cfg.db_path, self.cfg.jsonl_log)
        self.retriever = Retriever(self.store, self.embedder, self.cfg.rrf_k)
        self.rewriter = make_rewriter(self.cfg.rewriter, self.llm)
        self.reranker = make_reranker(self.cfg.reranker, self.llm)

    def set_pipeline(self, retrieval=None, reranker=None, rewriter=None, top_k=None):
        """Switch retrieval stages on an existing index (used by the evaluation harness to avoid re-embedding)."""
        if retrieval: self.cfg.retrieval = retrieval
        if reranker: self.cfg.reranker = reranker
        if rewriter: self.cfg.rewriter = rewriter
        if top_k: self.cfg.top_k = top_k
        self.rewriter = make_rewriter(self.cfg.rewriter, self.llm)
        self.reranker = make_reranker(self.cfg.reranker, self.llm)

    def close(self):
        self.store.close()
        self.log.db.close()

    # ---------------- ingestion ----------------
    def ingest(self, path: str) -> dict:
        p = Path(path)
        files = [f for f in (sorted(p.rglob("*")) if p.is_dir() else [p]) if f.suffix.lower() in SUPPORTED]
        summary = {"ingested": 0, "skipped_unchanged": 0, "chunks": 0, "embed_tokens": 0, "failed": []}
        for f in files:
            try:
                text = load(f)
                sha = hashlib.sha256(text.encode()).hexdigest()
                if self.store.doc_sha(str(f)) == sha:
                    summary["skipped_unchanged"] += 1
                    continue
                title = doc_title(text, f.stem)
                chunks = (fixed_chunks(text, self.cfg.chunk_tokens) if self.cfg.chunk_strategy == "fixed"
                          else chunk_text(text, self.cfg.chunk_tokens, self.cfg.chunk_overlap_tokens,
                                          title if self.cfg.chunk_title else ""))
                if not chunks:
                    continue
                vecs, toks = self.embedder.embed([c.embed_text for c in chunks])
                self.store.replace_doc(str(f), sha, time.time(), chunks, vecs, title)
                summary["ingested"] += 1
                summary["chunks"] += len(chunks)
                summary["embed_tokens"] += toks
            except Exception as e:  # keep going; report at the end
                summary["failed"].append(f"{f}: {e}")
        return summary

    # ---------------- query ----------------
    def _has_evidence(self, h) -> bool:
        if h.vec_score >= self.cfg.min_score:
            return True
        return self.cfg.retrieval != "vector" and h.coverage >= self.cfg.min_coverage

    def ask(self, question: str, history: list | None = None) -> dict:
        cfg, t = self.cfg, Timer()
        t0 = time.perf_counter()
        history = [{"q": str(h.get("q", ""))[:500], "a": str(h.get("a", ""))[:1000]} for h in (history or [])[-3:]]

        with t.span("rewrite"):
            rw = self.rewriter.rewrite(question, history)
        tr = time.perf_counter()
        cands, info, etok = self.retriever.retrieve(rw, cfg.retrieval, cfg.candidates)
        t.ms["embed"] = info["embed_ms"]
        t.ms["search"] = round((time.perf_counter() - tr) * 1000 - info["embed_ms"], 2)
        with t.span("rerank"):
            ranked, rin, rout = self.reranker.rerank(rw, cands, self.retriever.idf) if (self.reranker and cands) \
                else (cands, 0, 0)
        hits = [h for h in ranked[:cfg.top_k] if self._has_evidence(h)]

        with t.span("generate"):
            if hits:
                ans = self.llm.generate(rw.standalone, hits, cfg.max_output_tokens)
            else:  # nothing relevant retrieved: skip the LLM call entirely
                ans = Answer(NO_ANSWER, 0, 0, self.llm.model)
        q = score(ans.text, hits, cfg.min_score)

        cit = None
        final_answer = ans.text
        with t.span("cite"):
            if cfg.rank_citations and hits and not q["abstained"]:
                cit = rank_citations(ans.text, hits)
                final_answer = cit["answer"]
                if cit["unsupported"]:
                    q["flags"].append("unsupported_claims")
        cited_rank = {c["chunk_id"]: c["rank"] for c in (cit or {}).get("citations", [])}

        judge = None
        if hits and cfg.judge_sample_rate and hasattr(self.llm, "judge") and random.random() < cfg.judge_sample_rate:
            judge = self.llm.judge(question, final_answer, hits)

        pin, pout = cfg.llm_price()
        jt = (judge or {}).get("judge_in", 0), (judge or {}).get("judge_out", 0)
        aux_in, aux_out = rw.in_tokens + rin, rw.out_tokens + rout
        usd = ((ans.input_tokens + jt[0] + aux_in) * pin + (ans.output_tokens + jt[1] + aux_out) * pout
               + etok * cfg.embed_price()) / 1e6
        total = round((time.perf_counter() - t0) * 1000, 2)
        result = {
            "question": question, "answer": final_answer, "answer_raw": ans.text, "model": ans.model,
            "retrieved": [{"source": h.doc_source, "heading": h.heading, "score": round(h.score, 3),
                           "vec": round(h.vec_score, 3), "bm25": round(h.bm25, 2), "coverage": h.coverage,
                           "rerank": h.rerank, "chunk_id": h.chunk_id, "cited_rank": cited_rank.get(h.chunk_id),
                           "text": h.text} for h in hits],
            "citations": (cit or {}).get("citations", []), "citation_info": cit,
            "trace": {"rewritten": rw.standalone, "variants": rw.variants, "retrieval": cfg.retrieval,
                      "reranker": cfg.reranker, "rewriter": cfg.rewriter, "candidates": len(cands),
                      "top_candidates": [{"chunk_id": h.chunk_id, "source": h.doc_source, "heading": h.heading,
                                          "fused": round(h.fused, 4), "vec": round(h.vec_score, 3),
                                          "bm25": round(h.bm25, 2), "rerank": h.rerank} for h in ranked[:8]]},
            "latency_ms": {**t.ms, "total": total},
            "cost": {"embed_tokens": etok, "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens,
                     "aux_input_tokens": aux_in, "aux_output_tokens": aux_out, "judge_tokens": sum(jt),
                     "usd": round(usd, 6)},
            "quality": q, "judge": judge,
        }
        result["query_id"] = self.log.write(result)
        return result
