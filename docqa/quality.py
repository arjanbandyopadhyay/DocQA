"""Cheap, always-on answer-quality signals (no LLM needed). Use the LLM judge / eval set for ground truth."""
from __future__ import annotations
import re
from .text_utils import content_words, sentences
from .generate import NO_ANSWER

_CITE = re.compile(r"\[(\d+)\]")


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return a.startswith("i don't know") or "cannot find" in a or "not contain" in a


def groundedness(answer: str, hits) -> float:
    """Mean fraction of each answer sentence's content words that appear in the retrieved context.
    ~1.0 = fully supported lexically; low values flag likely hallucination."""
    ctx = set(content_words(" ".join(h.text for h in hits)))
    scores = []
    for s in sentences(_CITE.sub("", answer)):
        w = content_words(s)
        if w:
            scores.append(sum(x in ctx for x in w) / len(w))
    return round(sum(scores) / len(scores), 3) if scores else 0.0


def citation_check(answer: str, n_hits: int) -> dict:
    cites = [int(c) for c in _CITE.findall(answer)]
    return {"n_citations": len(cites), "citations_valid": all(1 <= c <= n_hits for c in cites)}


def score(answer: str, hits, min_score: float) -> dict:
    top = max((h.vec_score for h in hits), default=0.0)
    abst = is_abstention(answer)
    cc = citation_check(answer, len(hits))
    g = groundedness(answer, hits) if not abst else None
    flags = []
    if not abst and g is not None and g < 0.6:
        flags.append("low_groundedness")
    if not abst and cc["n_citations"] == 0:
        flags.append("no_citation")
    if not cc["citations_valid"]:
        flags.append("bad_citation")
    if top < min_score and not abst:
        flags.append("answered_without_evidence")
    return {"top_score": round(top, 3), "abstained": abst, "groundedness": g, **cc, "flags": flags}
