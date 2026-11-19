"""Human review / manual authoring of evaluation questions.
    python bench/real/review.py corpus/ candidates.jsonl questions.jsonl     # accept/edit/reject drafted candidates
    python bench/real/review.py corpus/ --add questions.jsonl                # write your own (best for paraphrases!)
Accepting a candidate re-checks its quote against the real document. Hand-written paraphrases matter: LLM-drafted
questions tend to echo the passage, which flatters keyword search."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docqa.loaders import load                      # noqa: E402
from lib import assign_split, lexical_overlap, quote_covered  # noqa: E402


def next_id(path: str) -> str:
    n = sum(1 for l in open(path) if l.strip()) if Path(path).exists() else 0
    return f"q{n + 1:03d}"


def validate(corpus: Path, q: dict) -> list[str]:
    errs = []
    if not q["question"].strip():
        errs.append("empty question")
    if q["type"] != "unanswerable":
        if not q["evidence"]:
            errs.append("answerable question needs evidence")
        for e in q["evidence"]:
            f = corpus / e["source"]
            if not f.exists():
                errs.append(f"source not found: {e['source']}")
            elif not quote_covered(load(f), e["quote"], 0.95):
                errs.append(f"quote not found verbatim in {e['source']}")
        if not q.get("gold_answer", "").strip():
            errs.append("answerable question needs a gold answer")
    return errs


def commit(corpus: Path, q: dict, out: str) -> tuple[bool, list[str]]:
    errs = validate(corpus, q)
    if errs:
        return False, errs
    rec = {"id": next_id(out), "question": q["question"].strip(), "gold_answer": q.get("gold_answer", "").strip(),
           "evidence": q["evidence"], "type": q["type"]}
    if q.get("history"):
        rec["history"] = q["history"]
    rec["split"] = assign_split(rec["id"])
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return True, []


def review(corpus: Path, cand_path: str, out: str):
    cands = [json.loads(l) for l in open(cand_path) if l.strip()]
    for i, c in enumerate(cands, 1):
        print(f"\n[{i}/{len(cands)}] type={c['type']}  overlap={c.get('overlap', '-')}\n  Q: {c['question']}\n  A: {c['gold_answer'] or '(unanswerable)'}")
        for e in c["evidence"]:
            print(f"  evidence ({e['source']}): {e['quote']}")
        k = input("  [a]ccept  [e]dit question  [r]eject  [q]uit > ").strip().lower()
        if k == "q":
            break
        if k == "e":
            c["question"] = input("  new question: ").strip() or c["question"]
            k = "a"
        if k == "a":
            ok, errs = commit(corpus, c, out)
            print("  saved" if ok else f"  NOT saved: {errs}")


def add(corpus: Path, out: str):
    print("Add questions (Ctrl-C to stop). Types: factoid | paraphrase | multi-chunk | unanswerable | followup")
    while True:
        q = {"type": input("\ntype: ").strip() or "factoid", "question": input("question: ").strip()}
        q["gold_answer"], q["evidence"] = "", []
        if q["type"] != "unanswerable":
            q["gold_answer"] = input("gold answer: ").strip()
            while True:
                src = input("evidence source (path relative to corpus, blank to finish): ").strip()
                if not src:
                    break
                q["evidence"].append({"source": src, "quote": input("verbatim quote: ").strip()})
        if q["type"] == "followup":
            q["history"] = [{"q": input("previous question: ").strip(), "a": ""}]
        ok, errs = commit(corpus, q, out)
        print("saved" if ok else f"NOT saved: {errs}")


if __name__ == "__main__":
    corpus = Path(sys.argv[1])
    if "--add" in sys.argv:
        add(corpus, sys.argv[sys.argv.index("--add") + 1])
    else:
        review(corpus, sys.argv[2], sys.argv[3])
