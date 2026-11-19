import re

STOPWORDS = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its this
that these those do does did have has had not no yes can could should would may might will shall what which who whom
how when where why than then so such into about over under per i you he she we they them his her our your their""".split())

_WORD = re.compile(r"[a-z0-9]+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'])|\n{2,}")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def stem(w: str) -> str:
    """Very light suffix stripping so 'processed'/'processing'/'processes' match."""
    for suf in ("ingly", "edly", "ing", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def content_words(text: str) -> list[str]:
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def est_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token). Used only where the provider doesn't report usage."""
    return max(1, len(text) // 4)


_ENT = re.compile(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]{2,}\b")


def entities(text: str) -> list[str]:
    """Capitalised words that are not sentence-initial: a cheap named-entity heuristic."""
    return _ENT.findall(text)
