"""Citation ranking + repair.
For every answer sentence find which retrieved chunks actually support it (share of its content words found in a
chunk sentence/adjacent pair, with title+heading as context). Then:
  * rank the chunks by how much of the answer they support  -> citation [1] is the strongest source
  * rewrite the inline markers from verified support (drops wrong citations, adds missing ones)
  * report model-citation precision/recall and unsupported sentences."""
from __future__ import annotations
import re
from .text_utils import content_words, sentences

_SPLIT = re.compile(r".+?[.!?]+(?:\s*\[\d+\])*(?=\s+[A-Z0-9\[(\"']|\s*$)", re.S)
_CITE = re.compile(r"\[(\d+)\]")


def split_answer(answer: str) -> list:
    pos, segs = 0, []
    for m in _SPLIT.finditer(answer):
        segs.append(m.group(0))
        pos = m.end()
    if answer[pos:].strip():
        segs.append(answer[pos:].strip())
    out = []
    for seg in segs:
        text = re.sub(r"\s*\[\d+\]", "", seg).strip()
        if text:
            out.append((text, [int(c) for c in _CITE.findall(seg)]))
    return out


_CRIT = re.compile(r"\b[A-Z][A-Za-z0-9]{2,}\b|\b\d+(?:[.,]\d+)*\b")


def critical_terms(text: str) -> set:
    """Numbers and named entities (capitalised, not sentence-initial) that a supporting chunk MUST contain."""
    first = text.lstrip()[:1]
    toks = _CRIT.findall(text)
    if toks and first.isupper() and text.lstrip().startswith(toks[0]):
        toks = toks[1:]            # drop the sentence-initial word: it is capitalised only because it starts the sentence
    return {w for t in toks for w in content_words(t)}


def _windows(hit):
    ctx = set(content_words(f"{hit.title} {hit.heading}"))
    sents = sentences(hit.text) or [hit.text]
    sets = [set(content_words(s)) for s in sents]
    wins = [(sents[i], sets[i] | ctx) for i in range(len(sents))]
    wins += [(f"{sents[i]} {sents[i + 1]}", (sets[i] | sets[i + 1]) | ctx) for i in range(len(sents) - 1)]
    return wins


def _support(sset: set, crit: set, wins) -> tuple:
    best, ev = 0.0, ""
    for text, ws in wins:
        if crit - ws:              # a required number/entity is missing: this window cannot support the claim
            continue
        sc = len(sset & ws) / len(sset)
        if sc > best:
            best, ev = sc, text
    return best, ev


def rank_citations(answer: str, hits: list, min_support: float = 0.6) -> dict:
    segs = split_answer(answer)
    empty = {"answer": answer, "citations": [], "unsupported": [], "precision": None, "recall": None,
             "dropped": 0, "added": 0}
    if not hits or not segs:
        return empty
    wins = [_windows(h) for h in hits]
    chunk_score = [0.0] * len(hits)
    chunk_sents: list[list[int]] = [[] for _ in hits]
    chunk_ev: list[str] = [""] * len(hits)
    plan, n_claims = [], 0
    for si, (text, cites) in enumerate(segs):
        sset = set(content_words(text))
        if not sset:
            plan.append(None)
            continue
        n_claims += 1
        sup = [_support(sset, critical_terms(text), w) for w in wins]
        good = sorted([i for i, (sc, _) in enumerate(sup) if sc >= min_support], key=lambda i: (-sup[i][0], i))
        # keep the model's own citations when verified; otherwise fall back to the single best supporter
        kept = [c - 1 for c in dict.fromkeys(cites) if 1 <= c <= len(hits) and (c - 1) in good][:2]
        chosen = kept or good[:1]
        for i in chosen:
            chunk_score[i] += sup[i][0]
            chunk_sents[i].append(si)
            chunk_ev[i] = chunk_ev[i] or sup[i][1]
        plan.append((good, chosen, cites))
    order = sorted((i for i in range(len(hits)) if chunk_score[i] > 0), key=lambda i: (-chunk_score[i], i))
    rank = {i: r for r, i in enumerate(order, 1)}

    parts, unsupported, correct, wrong, supported, cited_right = [], [], 0, 0, 0, 0
    for si, (text, _) in enumerate(segs):
        row = plan[si]
        if row is None:
            parts.append(text)
            continue
        good, chosen, cites = row
        parts.append(f"{text} {''.join(f'[{rank[i]}]' for i in sorted(chosen, key=lambda i: rank[i]))}".strip())
        if not good:
            unsupported.append(text)
        else:
            supported += 1
            cited_right += any((c - 1) in good for c in cites)
        for c in cites:
            if 1 <= c <= len(hits) and (c - 1) in good:
                correct += 1
            else:
                wrong += 1
    pairs = correct + wrong
    citations = [{"rank": rank[i], "chunk_id": hits[i].chunk_id, "source": hits[i].doc_source,
                  "heading": hits[i].heading, "support": round(chunk_score[i] / n_claims, 3) if n_claims else 0.0,
                  "evidence": chunk_ev[i][:240], "sentences": chunk_sents[i], "retrieved_position": i + 1}
                 for i in order]
    return {"answer": " ".join(parts), "citations": citations, "unsupported": unsupported,
            "precision": round(correct / pairs, 3) if pairs else None,
            "recall": round(cited_right / supported, 3) if supported else None,
            "dropped": wrong, "added": supported - cited_right}
