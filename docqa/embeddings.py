"""Embedders. All return (L2-normalised float32 matrix, tokens_consumed)."""
from __future__ import annotations
import hashlib
import math
from collections import Counter
import numpy as np
from .text_utils import content_words, est_tokens


class HashingEmbedder:
    """Offline, deterministic, dependency-free. Hashes unigrams+bigrams into a fixed-size
    signed vector (sublinear TF). Lexical rather than semantic: good for demos/tests,
    swap in a real model for production."""
    name = "hashing"

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _h(self, tok: str) -> tuple[int, int]:
        d = hashlib.blake2b(tok.encode(), digest_size=8).digest()
        v = int.from_bytes(d, "little")
        return v % self.dim, 1 if (v >> 63) & 1 else -1

    def embed(self, texts: list[str]):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        toks = 0
        for i, t in enumerate(texts):
            toks += est_tokens(t)
            w = content_words(t)
            feats = Counter(w) + Counter(f"{a}_{b}" for a, b in zip(w, w[1:]))
            for f, c in feats.items():
                j, s = self._h(f)
                out[i, j] += s * (1 + math.log(c))
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9), toks


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # pip install sentence-transformers
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts):
        v = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32), sum(est_tokens(t) for t in texts)


class VoyageEmbedder:
    name = "voyage"

    def __init__(self, model: str = "voyage-3.5"):
        import voyageai  # pip install voyageai ; needs VOYAGE_API_KEY
        self.client, self.model, self.dim = voyageai.Client(), model, 1024

    def embed(self, texts):
        r = self.client.embed(texts, model=self.model)
        v = np.asarray(r.embeddings, dtype=np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        return v, r.total_tokens


def make_embedder(name: str):
    return {"hashing": HashingEmbedder, "sentence-transformers": SentenceTransformerEmbedder,
            "voyage": VoyageEmbedder}[name]()
