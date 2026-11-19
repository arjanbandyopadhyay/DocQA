"""Structure-aware chunking: split on headings/paragraphs, pack sentences up to a token budget,
carry a sentence-level overlap between consecutive chunks, and keep the nearest heading as metadata."""
from __future__ import annotations
import re
from dataclasses import dataclass
from .text_utils import sentences, est_tokens

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    idx: int
    text: str          # clean body text (what gets shown / sent to the LLM)
    heading: str
    n_tokens: int
    embed_text: str = ""  # "Doc title > Heading\nbody": what gets embedded, so a chunk knows where it came from

    def __post_init__(self):
        self.embed_text = self.embed_text or self.text


def _sections(text: str):
    """Yield (heading, body) pairs. Markdown headings define sections; plain text is one section."""
    heading, buf = "", []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            if "".join(buf).strip():
                yield heading, "\n".join(buf).strip()
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        yield heading, "\n".join(buf).strip()


def chunk_text(text: str, chunk_tokens: int = 220, overlap_tokens: int = 40, title: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(text):
        sents = sentences(body)
        # hard-split any single sentence that is larger than the budget
        flat: list[str] = []
        for s in sents:
            if est_tokens(s) > chunk_tokens:
                step = chunk_tokens * 4
                flat.extend(s[i:i + step] for i in range(0, len(s), step))
            else:
                flat.append(s)

        cur: list[str] = []
        cur_tok = 0
        for s in flat:
            t = est_tokens(s)
            if cur and cur_tok + t > chunk_tokens:
                chunks.append(_make(len(chunks), cur, heading, title))
                # overlap: keep trailing sentences up to overlap budget
                keep, kt = [], 0
                for prev in reversed(cur):
                    pt = est_tokens(prev)
                    if kt + pt > overlap_tokens:
                        break
                    keep.insert(0, prev)
                    kt += pt
                cur, cur_tok = keep, kt
            cur.append(s)
            cur_tok += t
        if cur and (not chunks or " ".join(cur) != chunks[-1].text):
            chunks.append(_make(len(chunks), cur, heading, title))
    return chunks


def _make(idx: int, sents: list[str], heading: str, title: str = "") -> Chunk:
    text = " ".join(sents)
    header = " > ".join(x for x in (title, heading) if x)
    embed_text = f"{header}\n{text}" if header else text
    return Chunk(idx=idx, text=text, heading=heading, n_tokens=est_tokens(embed_text), embed_text=embed_text)


def doc_title(text: str, fallback: str) -> str:
    """First markdown H1 if present, else the file name."""
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
        if line.strip():
            break
    return fallback


def fixed_chunks(text: str, chunk_tokens: int = 220) -> list[Chunk]:
    """Naive baseline: fixed-size windows snapped to whitespace, no overlap, ignores headings/sentences."""
    size, out, i = chunk_tokens * 4, [], 0
    text = text.replace("#", "")
    while i < len(text):
        j = min(len(text), i + size)
        if j < len(text):
            k = text.rfind(" ", i, j)
            j = k if k > i else j
        piece = text[i:j].strip()
        if piece:
            out.append(Chunk(len(out), piece, "", est_tokens(piece)))
        i = j
    return out
