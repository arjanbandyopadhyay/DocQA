import argparse
import json
from .config import Config
from .evaluate import run_eval
from .pipeline import DocQA


def main():
    ap = argparse.ArgumentParser(prog="docqa")
    ap.add_argument("--db", default=None)
    ap.add_argument("--embedder", choices=["hashing", "sentence-transformers", "voyage"])
    ap.add_argument("--llm", choices=["extractive", "anthropic"])
    ap.add_argument("--model")
    ap.add_argument("--retrieval", choices=["vector", "bm25", "hybrid"])
    ap.add_argument("--reranker", choices=["none", "feature", "cross-encoder", "llm"])
    ap.add_argument("--rewriter", choices=["none", "rules", "llm"])
    ap.add_argument("--judge-rate", type=float, default=0.0, help="fraction of queries scored by LLM judge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest"); s.add_argument("path")
    s = sub.add_parser("ask"); s.add_argument("question")
    s = sub.add_parser("eval"); s.add_argument("file")
    s = sub.add_parser("stats"); s.add_argument("--last", type=int, default=1000)
    s = sub.add_parser("feedback"); s.add_argument("query_id", type=int); s.add_argument("rating", choices=["up", "down"])
    a = ap.parse_args()

    cfg = Config()
    if a.db: cfg.db_path = a.db
    if a.embedder: cfg.embedder = a.embedder
    if a.llm: cfg.llm = a.llm
    if a.model: cfg.llm_model = a.model
    if a.retrieval: cfg.retrieval = a.retrieval
    if a.reranker: cfg.reranker = a.reranker
    if a.rewriter: cfg.rewriter = a.rewriter
    cfg.judge_sample_rate = a.judge_rate
    qa = DocQA(cfg)

    if a.cmd == "ingest":
        print(json.dumps({**qa.ingest(a.path), **qa.store.stats()}, indent=2))
    elif a.cmd == "ask":
        r = qa.ask(a.question)
        print(f"\n{r['answer']}\n")
        if r["trace"]["rewritten"] != r["question"]:
            print(f"  searched as: {r['trace']['rewritten']}")
        for c in r["citations"]:
            print(f"  [{c['rank']}] {c['source']} › {c['heading'] or '-'}  (support {c['support']})\n      \"{c['evidence'][:110]}\"")
        print(f"\n  latency {r['latency_ms']}\n  cost    {r['cost']}\n  quality {r['quality']}\n  query_id={r['query_id']}")
    elif a.cmd == "eval":
        print(json.dumps(run_eval(qa, a.file), indent=2))
    elif a.cmd == "stats":
        print(json.dumps({"index": qa.store.stats(), **qa.log.report(a.last)}, indent=2))
    elif a.cmd == "feedback":
        qa.log.feedback(a.query_id, a.rating == "up"); print("recorded")


if __name__ == "__main__":
    main()
