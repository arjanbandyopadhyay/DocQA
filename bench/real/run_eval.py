"""Run the evaluation grid on real documents + reviewed questions and write a report with confidence intervals.
  # offline sanity run (no keys):
  python bench/real/run_eval.py corpus/ questions.jsonl --split dev
  # real models (needs ANTHROPIC_API_KEY, VOYAGE_API_KEY or sentence-transformers):
  python bench/real/run_eval.py corpus/ questions.jsonl --split dev --embedder voyage --llm anthropic --judge
Tune on --split dev; report ONCE on --split test."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import DEFAULT_GRID, Judge, evaluate, load_questions, write_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus"); ap.add_argument("questions")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--embedder", default="hashing", choices=["hashing", "sentence-transformers", "voyage"])
    ap.add_argument("--llm", default="extractive", choices=["extractive", "anthropic"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge", action="store_true", help="LLM-judge answer correctness (needs --llm anthropic)")
    ap.add_argument("--grid", help="JSON file: list of {name,retrieval,reranker,rewriter,top_k?}")
    ap.add_argument("--top-k", type=int, default=4); ap.add_argument("--chunk-tokens", type=int, default=220)
    ap.add_argument("--limit", type=int); ap.add_argument("--out", default="eval_report")
    ap.add_argument("--estimate", action="store_true", help="print call counts and exit")
    a = ap.parse_args()

    qs = load_questions(a.questions, a.split)[: a.limit]
    grid = json.load(open(a.grid)) if a.grid else DEFAULT_GRID
    if not qs:
        sys.exit("no questions in this split")
    if a.estimate:
        gen = len(qs) * len(grid) if a.llm == "anthropic" else 0
        aux = sum(len(qs) for g in grid if g["rewriter"] == "llm") + sum(len(qs) for g in grid if g["reranker"] == "llm")
        ans = sum(1 for q in qs if q["evidence"]) * len(grid) if a.judge else 0
        print(f"{len(qs)} questions x {len(grid)} configs. LLM calls <= generation {gen} + rewrite/rerank {aux} + judge {ans}"
              f" (judge results are cached on disk). Multiply by your model's per-call price before running.")
        return
    llm = None
    if a.llm == "anthropic":
        from docqa.config import Config
        from docqa.generate import AnthropicLLM
        llm = AnthropicLLM(a.model or Config().llm_model)
    judge = Judge(llm, f"{a.out}_judge_cache.json") if (a.judge and llm) else None
    if a.judge and not llm:
        sys.exit("--judge needs --llm anthropic")
    res = evaluate(a.corpus, qs, grid, a.embedder, llm, judge, a.top_k, a.chunk_tokens)
    path = write_report(res, a.out, f"Evaluation ({a.split} split)")
    print(open(path).read())


if __name__ == "__main__":
    main()
