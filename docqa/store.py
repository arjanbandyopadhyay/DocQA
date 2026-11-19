"""SQLite-backed vector store with exact cosine search via numpy, plus an in-memory snapshot that the
BM25 index and reranker share. Fine up to a few hundred thousand chunks; beyond that swap in FAISS/pgvector."""
from __future__ import annotations
import sqlite3
from dataclasses import dataclass
import numpy as np


@dataclass
class Hit:
    chunk_id: int
    doc_source: str
    heading: str
    text: str
    score: float                      # final ordering score (RRF fused, or reranker score once reranked)
    title: str = ""
    vec_score: float | None = None    # cosine similarity to the (best) query variant
    bm25: float = 0.0                 # lexical score for the main query
    coverage: float = 0.0             # fraction of query terms (incl. synonyms) present in the chunk
    rerank: float | None = None
    fused: float = 0.0

    def __post_init__(self):
        if self.vec_score is None:
            self.vec_score = self.score


@dataclass
class Snapshot:
    version: int
    ids: list
    mat: np.ndarray
    meta: list   # (source, title, heading, text) per row


class VectorStore:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, source TEXT UNIQUE, sha TEXT, ingested_at REAL);
        CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INTEGER REFERENCES docs(id) ON DELETE CASCADE,
            idx INTEGER, heading TEXT, text TEXT, n_tokens INTEGER, embedding BLOB);
        CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
        """)
        self.db.execute("PRAGMA foreign_keys=ON")
        if "title" not in {r[1] for r in self.db.execute("PRAGMA table_info(docs)")}:
            self.db.execute("ALTER TABLE docs ADD COLUMN title TEXT DEFAULT ''")
        self.db.commit()
        self.version = 0
        self._snap: Snapshot | None = None

    def close(self):
        self.db.close()

    # --- meta guards against mixing embedders --------------------------------
    def check_embedder(self, name: str, dim: int):
        row = self.db.execute("SELECT v FROM meta WHERE k='embedder'").fetchone()
        if row and row[0] != f"{name}:{dim}":
            raise RuntimeError(f"Index built with {row[0]} but current embedder is {name}:{dim}. Re-ingest.")
        self.db.execute("INSERT OR REPLACE INTO meta VALUES('embedder',?)", (f"{name}:{dim}",))
        self.db.commit()

    def doc_sha(self, source: str):
        r = self.db.execute("SELECT sha FROM docs WHERE source=?", (source,)).fetchone()
        return r[0] if r else None

    def _dirty(self):
        self.version += 1
        self._snap = None

    def replace_doc(self, source: str, sha: str, ts: float, chunks, vecs: np.ndarray, title: str = ""):
        self.db.execute("DELETE FROM docs WHERE source=?", (source,))
        cur = self.db.execute("INSERT INTO docs(source, sha, ingested_at, title) VALUES(?,?,?,?)",
                              (source, sha, ts, title))
        did = cur.lastrowid
        self.db.executemany(
            "INSERT INTO chunks(doc_id, idx, heading, text, n_tokens, embedding) VALUES(?,?,?,?,?,?)",
            [(did, c.idx, c.heading, c.text, c.n_tokens, v.astype(np.float32).tobytes()) for c, v in zip(chunks, vecs)])
        self.db.commit()
        self._dirty()

    def delete_doc(self, source: str) -> bool:
        n = self.db.execute("DELETE FROM docs WHERE source=?", (source,)).rowcount
        self.db.commit()
        self._dirty()
        return n > 0

    def snapshot(self) -> Snapshot:
        if self._snap is None:
            rows = self.db.execute(
                "SELECT c.id, d.source, d.title, c.heading, c.text, c.embedding FROM chunks c "
                "JOIN docs d ON d.id=c.doc_id ORDER BY c.id").fetchall()
            mat = (np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows])
                   if rows else np.zeros((0, 1), dtype=np.float32))
            self._snap = Snapshot(self.version, [r[0] for r in rows], mat, [(r[1], r[2] or "", r[3], r[4]) for r in rows])
        return self._snap

    def search(self, qvec: np.ndarray, k: int) -> list[Hit]:
        """Plain vector search (kept for simple use and tests; the pipeline uses Retriever)."""
        s = self.snapshot()
        if not s.ids:
            return []
        scores = s.mat @ qvec
        out = []
        for i in np.argsort(-scores)[:k]:
            src, title, heading, text = s.meta[i]
            out.append(Hit(s.ids[i], src, heading, text, float(scores[i]), title=title, vec_score=float(scores[i])))
        return out

    def list_docs(self):
        return [{"source": r[0], "title": r[3], "chunks": r[1], "ingested_at": r[2]} for r in self.db.execute(
            "SELECT d.source, COUNT(c.id), d.ingested_at, d.title FROM docs d LEFT JOIN chunks c ON c.doc_id=d.id "
            "GROUP BY d.id ORDER BY d.source")]

    def stats(self):
        d = self.db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        c, t = self.db.execute("SELECT COUNT(*), COALESCE(SUM(n_tokens),0) FROM chunks").fetchone()
        return {"docs": d, "chunks": c, "chunk_tokens": t}
