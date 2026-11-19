"""Central configuration. Everything is overridable via env vars or constructor args."""
from __future__ import annotations
import os
from dataclasses import dataclass, field

# USD per 1M tokens as (input, output). PLACEHOLDERS: verify against current provider
# pricing before trusting the cost numbers. Local/offline backends cost 0.
LLM_PRICING = {
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-haiku-5-5": (1.00, 5.00),
    "extractive": (0.0, 0.0),
}
EMBED_PRICING = {  # USD per 1M tokens
    "hashing": 0.0,
    "sentence-transformers": 0.0,
    "voyage": 0.06,
}


@dataclass
class Config:
    db_path: str = os.getenv("DOCQA_DB", "docqa.db")
    # chunking
    chunk_tokens: int = 220          # target size (approx tokens = chars / 4)
    chunk_overlap_tokens: int = 40
    chunk_title: bool = True           # prefix chunks with the document title when embedding
    chunk_strategy: str = "structure"  # structure | fixed (naive baseline used in benchmarks)
    # retrieval
    top_k: int = 4
    min_score: float = 0.05          # min dense similarity for a chunk to count as evidence
    min_coverage: float = 0.5        # ...or the share of query terms (incl. synonyms) the chunk contains
    retrieval: str = os.getenv("DOCQA_RETRIEVAL", "hybrid")   # vector | bm25 | hybrid
    candidates: int = 20             # pool size passed to the reranker
    rrf_k: int = 60
    reranker: str = os.getenv("DOCQA_RERANKER", "feature")    # none | feature | cross-encoder | llm
    rewriter: str = os.getenv("DOCQA_REWRITER", "rules")      # none | rules | llm
    rank_citations: bool = True      # verify + rank citations against retrieved chunks
    # backends
    embedder: str = os.getenv("DOCQA_EMBEDDER", "hashing")   # hashing | sentence-transformers | voyage
    llm: str = os.getenv("DOCQA_LLM", "extractive")          # extractive | anthropic
    llm_model: str = os.getenv("DOCQA_MODEL", "claude-sonnet-5-5")
    max_output_tokens: int = 500
    # observability
    judge_sample_rate: float = 0.0   # fraction of queries scored by an LLM judge (needs anthropic)
    jsonl_log: str | None = os.getenv("DOCQA_JSONL", "docqa_queries.jsonl")
    llm_pricing: dict = field(default_factory=lambda: dict(LLM_PRICING))
    embed_pricing: dict = field(default_factory=lambda: dict(EMBED_PRICING))

    def llm_price(self) -> tuple[float, float]:
        key = "extractive" if self.llm == "extractive" else self.llm_model
        return self.llm_pricing.get(key, (0.0, 0.0))

    def embed_price(self) -> float:
        return self.embed_pricing.get(self.embedder, 0.0)
