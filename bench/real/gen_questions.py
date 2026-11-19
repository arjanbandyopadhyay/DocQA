"""LLM-assisted question drafting (needs ANTHROPIC_API_KEY). Produces CANDIDATES that a human must review.
    python bench/real/gen_questions.py corpus/ candidates.jsonl --n 60 --unanswerable 12
Every drafted quote is checked to be VERBATIM in the source chunk (hallucinated evidence is rejected), and each
question's word overlap with its quote is recorded so you can see/limit how much it copies the document's wording."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docqa.chunking import chunk_text, doc_title            # noqa: E402
from docqa.loaders import SUPPORTED, load                   # noqa: E402
from docqa.text_utils import words                          # noqa: E402
from lib import lexical_overlap                             # noqa: E402

SYS_Q = ("You write evaluation questions for a document search system. Given ONE passage, write a question a real "
         "user would ask that this passage answers. Rules: the question must make sense without seeing the passage; "
         "do NOT copy distinctive phrases from the passage (use different wording, synonyms, rephrasing); the answer "
         "must be fully contained in the passage. Reply ONLY with JSON: "
         '{"question": "...", "answer": "<short reference answer>", "quote": "<the exact verbatim sentence from the passage that supports the answer>"}')
SYS_U = ("You write evaluation questions for a document search system. Given a document's title and opening, write "
         "{n} realistic questions a user might ask about the same TOPIC that this document does NOT answer. "
         'Reply ONLY with JSON: {{"questions": ["...", "..."]}}')


def _json(text):
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def verbatim(quote: str, chunk: str) -> bool:
    return " ".join(words(quote)) in " ".join(words(chunk))


def draft_answerable(corpus: Path, llm, n: int, seed: int = 0, max_overlap: float = 0.5, min_chars: int = 300):
    pool = []
    for f in sorted(corpus.rglob("*")):
        if f.suffix.lower() in SUPPORTED:
            text = load(f)
            for c in chunk_text(text, 220, 40, doc_title(text, f.stem)):
                if len(c.text) >= min_chars:
                    pool.append((str(f.relative_to(corpus)), c.text))
    random.Random(seed).shuffle(pool)
    out, rejected = [], {"bad_json": 0, "not_verbatim": 0, "too_much_overlap": 0}
    for src, chunk in pool:
        if len(out) >= n:
            break
        try:
            d = _json(llm.complete(SYS_Q, f"Passage:\n{chunk}", 300)[0])
            q, a, quote = d["question"].strip(), d["answer"].strip(), d["quote"].strip()
        except Exception:
            rejected["bad_json"] += 1
            continue
        if not verbatim(quote, chunk):
            rejected["not_verbatim"] += 1
            continue
        ev = [{"source": src, "quote": quote}]
        ov = lexical_overlap(q, ev)
        if ov > max_overlap:
            rejected["too_much_overlap"] += 1
            continue
        out.append({"question": q, "gold_answer": a, "evidence": ev, "type": "factoid", "overlap": round(ov, 3)})
    return out, rejected


def draft_unanswerable(corpus: Path, llm, n: int, seed: int = 0):
    files = [f for f in sorted(corpus.rglob("*")) if f.suffix.lower() in SUPPORTED]
    random.Random(seed).shuffle(files)
    out, per = [], max(1, n // max(1, min(len(files), 6)))
    for f in files:
        if len(out) >= n:
            break
        text = load(f)
        try:
            qs = _json(llm.complete(SYS_U.format(n=per), f"Title: {doc_title(text, f.stem)}\n\n{text[:1500]}", 300)[0])["questions"]
        except Exception:
            continue
        out += [{"question": q.strip(), "gold_answer": "", "evidence": [], "type": "unanswerable"} for q in qs[:per]]
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--unanswerable", type=int, default=12)
    ap.add_argument("--model", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-overlap", type=float, default=0.5)
    a = ap.parse_args()
    from docqa.config import Config
    from docqa.generate import AnthropicLLM
    llm = AnthropicLLM(a.model or Config().llm_model)
    ans, rej = draft_answerable(Path(a.corpus), llm, a.n, a.seed, a.max_overlap)
    un = draft_unanswerable(Path(a.corpus), llm, a.unanswerable, a.seed)
    with open(a.out, "w") as f:
        for c in ans + un:
            f.write(json.dumps({**c, "status": "candidate"}) + "\n")
    print(f"{len(ans)} answerable + {len(un)} unanswerable candidates -> {a.out}  (rejected: {rej})\n"
          f"Next: python bench/real/review.py {a.corpus} {a.out} questions.jsonl")


if __name__ == "__main__":
    main()
