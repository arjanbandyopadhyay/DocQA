"""Real-data evaluation library: evidence-based gold labels, LLM judge, bootstrap statistics, config-grid runner, report.

Question schema (JSONL, one per line):
  {"id","question","gold_answer","evidence":[{"source":"relative/path.md","quote":"verbatim span"}],
   "type":"factoid|paraphrase|multi-chunk|unanswerable|followup","history":[{"q","a"}]?, "split":"dev|test"?}
Gold is (source file + quote), NOT a chunk id, so results do not depend on how documents are chunked."""
from __future__ import annotations
import hashlib
import json
import os
import re
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docqa import DocQA, Config                                   # noqa: E402
from docqa.embeddings import make_embedder                       # noqa: E402
from docqa.generate import ExtractiveLLM                         # noqa: E402
from docqa.text_utils import content_words, words                # noqa: E402

TYPES = ["factoid", "paraphrase", "multi-chunk", "unanswerable", "followup"]


# ------------------------------------------------------------------ questions & gold matching
def assign_split(qid: str) -> str:
    """Deterministic 50/50 dev/test split by id hash: tune on dev, report on test."""
    return "test" if int(hashlib.sha1(qid.encode()).hexdigest()[:8], 16) % 2 else "dev"


def load_questions(path: str, split: str | None = None) -> list[dict]:
    qs = [json.loads(l) for l in open(path) if l.strip()]
    for q in qs:
        q.setdefault("split", assign_split(q["id"]))
        q.setdefault("evidence", [])
        q.setdefault("type", "unanswerable" if not q["evidence"] else "factoid")
    return [q for q in qs if split in (None, "all", q["split"])]


def _grams(toks, n=3):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def quote_covered(chunk_text: str, quote: str, thresh: float = 0.8) -> bool:
    """Does the chunk contain (most of) the verbatim evidence quote? Whitespace/markdown tolerant."""
    ct, qt = words(chunk_text), words(quote)
    if not qt:
        return False
    if len(qt) < 5:
        return all(w in set(ct) for w in qt)
    g = _grams(qt)
    return len(g & _grams(ct)) / len(g) >= thresh


def evidence_items_covered(hits: list[dict], evidence: list[dict]) -> list[bool]:
    return [any(h["source"].replace("\\", "/").endswith(e["source"].replace("\\", "/"))
                and quote_covered(h["text"], e["quote"]) for h in hits) for e in evidence]


def lexical_overlap(question: str, evidence: list[dict]) -> float:
    """Jaccard of content words between question and evidence quotes. High values mean the question copies the
    document's wording, which flatters keyword search (BM25) over semantic retrieval."""
    q = set(content_words(question))
    e = set(content_words(" ".join(x["quote"] for x in evidence)))
    return len(q & e) / len(q | e) if q | e else 0.0


# ------------------------------------------------------------------ answer correctness
def offline_match(answer: str, gold: str) -> float:
    """Offline proxy: share of the gold answer's content words present in the answer (markers stripped)."""
    g = set(content_words(gold))
    a = set(content_words(re.sub(r"\[\d+\]", "", answer)))
    return len(g & a) / len(g) if g else 0.0


class Judge:
    """LLM judge for answer correctness against the gold answer. Results are cached on disk so reruns are free."""
    SYSTEM = ("You grade answers to questions against a reference answer. Reply ONLY with JSON "
              '{"correct": true|false, "reason": "<short>"}. correct=true if the candidate states the same facts as '
              "the reference (extra detail is fine, contradiction or missing key facts is not). Ignore [n] markers.")

    def __init__(self, llm, cache: str | None = None):
        self.llm, self.cache_path = llm, cache
        self.cache = json.load(open(cache)) if cache and os.path.exists(cache) else {}
        self.calls = 0

    def correct(self, question: str, gold: str, answer: str) -> bool:
        key = hashlib.sha1(f"{question}|{gold}|{answer}".encode()).hexdigest()
        if key not in self.cache:
            text, _, _ = self.llm.complete(self.SYSTEM, f"Question: {question}\nReference: {gold}\nCandidate: {answer}", 150)
            self.calls += 1
            try:
                ok = bool(json.loads(text[text.index("{"): text.rindex("}") + 1])["correct"])
            except Exception:
                ok = False
            self.cache[key] = ok
            if self.cache_path:
                json.dump(self.cache, open(self.cache_path, "w"))
        return self.cache[key]


# ------------------------------------------------------------------ statistics
def bootstrap_ci(values, n: int = 2000, seed: int = 0) -> tuple:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return (None, None, None)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return (round(float(v.mean()), 3), round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3))


def paired_diff_ci(a, b, n: int = 2000, seed: int = 0) -> tuple:
    """CI for mean(b - a) over the same questions. If it excludes 0, the difference is unlikely to be noise."""
    return bootstrap_ci(np.asarray(b, dtype=float) - np.asarray(a, dtype=float), n, seed)


# ------------------------------------------------------------------ runner
DEFAULT_GRID = [
    {"name": "vector", "retrieval": "vector", "reranker": "none", "rewriter": "none"},
    {"name": "bm25", "retrieval": "bm25", "reranker": "none", "rewriter": "none"},
    {"name": "hybrid", "retrieval": "hybrid", "reranker": "none", "rewriter": "none"},
    {"name": "hybrid+rerank", "retrieval": "hybrid", "reranker": "feature", "rewriter": "none"},
    {"name": "hybrid+rerank+rewrite", "retrieval": "hybrid", "reranker": "feature", "rewriter": "rules"},
]


def evaluate(corpus: str, questions: list[dict], grid: list[dict] | None = None, embedder: str = "hashing",
             llm=None, judge: Judge | None = None, top_k: int = 4, chunk_tokens: int = 220, workdir: str | None = None):
    grid = grid or DEFAULT_GRID
    llm = llm or ExtractiveLLM()
    emb = make_embedder(embedder)
    workdir = workdir or tempfile.mkdtemp()
    cfg = Config(db_path=f"{workdir}/eval.db", jsonl_log=None, top_k=top_k, chunk_tokens=chunk_tokens,
                 embedder=embedder, llm="extractive" if isinstance(llm, ExtractiveLLM) else "anthropic")
    qa = DocQA(cfg, embedder=emb, llm=llm)
    ing = qa.ingest(corpus)                                   # embedded once; stages are switched per config
    out = {"meta": {"embedder": embedder, "llm": llm.model, "n_questions": len(questions), "top_k": top_k,
                    "chunk_tokens": chunk_tokens, "ingest": ing, "judge": bool(judge),
                    "type_counts": {t: sum(q["type"] == t for q in questions) for t in TYPES},
                    "mean_question_evidence_overlap": round(st.mean(
                        [lexical_overlap(q["question"], q["evidence"]) for q in questions if q["evidence"]] or [0]), 3)},
           "configs": {}}
    for g in grid:
        qa.set_pipeline(g["retrieval"], g["reranker"], g["rewriter"], g.get("top_k"))
        rows = []
        for q in questions:
            r = qa.ask(q["question"], q.get("history"))
            row = {"id": q["id"], "type": q["type"], "latency_ms": r["latency_ms"]["total"], "usd": r["cost"]["usd"],
                   "tokens": r["cost"]["input_tokens"] + r["cost"]["output_tokens"] + r["cost"]["aux_input_tokens"]
                   + r["cost"]["aux_output_tokens"], "abstained": bool(r["quality"]["abstained"]),
                   "groundedness": r["quality"]["groundedness"]}
            if q["evidence"]:
                cov = evidence_items_covered(r["retrieved"], q["evidence"])
                row["evidence_recall"] = sum(cov) / len(cov)
                row["hit"] = float(all(cov))
                first = [i for i, h in enumerate(r["retrieved"], 1)
                         if any(evidence_items_covered([h], [e])[0] for e in q["evidence"])]
                row["rr"] = 1 / first[0] if first else 0.0
                by_id = {h["chunk_id"]: h for h in r["retrieved"]}
                cited = [by_id[c["chunk_id"]] for c in sorted(r["citations"], key=lambda c: c["rank"]) if c["chunk_id"] in by_id]
                flags = [any(evidence_items_covered([h], [e])[0] for e in q["evidence"]) for h in cited]
                row["cite_top1"] = float(bool(flags and flags[0]))
                row["cite_precision"] = (sum(flags) / len(flags)) if flags else 0.0
                row["answer_match"] = float(offline_match(r["answer"], q["gold_answer"]) >= 0.6 and not row["abstained"])
                if judge:
                    row["answer_correct"] = float((not row["abstained"]) and judge.correct(q["question"], q["gold_answer"], r["answer"]))
            else:
                row["correct_abstain"] = float(row["abstained"])
            rows.append(row)
        out["configs"][g["name"]] = {"grid": g, "rows": rows}
    qa.close()
    return out


# ------------------------------------------------------------------ aggregation & report
def _col(rows, key, typ=None):
    return [r[key] for r in rows if key in r and r[key] is not None and (typ is None or r["type"] == typ)]


def summarize(results: dict) -> dict:
    names = list(results["configs"])
    base = names[0]
    key_correct = "answer_correct" if results["meta"]["judge"] else "answer_match"
    summ = {"key_correct": key_correct, "configs": {}, "by_type": {}, "paired_vs_baseline": {}}
    for n in names:
        rows = results["configs"][n]["rows"]
        lat = _col(rows, "latency_ms")
        summ["configs"][n] = {
            "evidence_hit": bootstrap_ci(_col(rows, "hit")), "mrr": bootstrap_ci(_col(rows, "rr")),
            "evidence_recall": bootstrap_ci(_col(rows, "evidence_recall")),
            "answer_correct": bootstrap_ci(_col(rows, key_correct)), "cite_top1": bootstrap_ci(_col(rows, "cite_top1")),
            "cite_precision": bootstrap_ci(_col(rows, "cite_precision")),
            "correct_abstain": bootstrap_ci(_col(rows, "correct_abstain")),
            "p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
            "usd_per_query": round(sum(_col(rows, "usd")) / max(1, len(rows)), 6),
            "tokens_per_query": round(sum(_col(rows, "tokens")) / max(1, len(rows)), 1)}
        summ["by_type"][n] = {t: (round(float(np.mean(_col(rows, "hit", t))), 2) if _col(rows, "hit", t) else None)
                              for t in TYPES if t != "unanswerable"}
    brows = results["configs"][base]["rows"]
    for n in names[1:]:
        rows = results["configs"][n]["rows"]
        pair = lambda k: ([r[k] for r, b in zip(rows, brows) if k in r and k in b],
                          [b[k] for r, b in zip(rows, brows) if k in r and k in b])
        d = {}
        for k, lab in [("hit", "evidence_hit"), (key_correct, "answer_correct")]:
            cur, bas = pair(k)
            d[lab] = paired_diff_ci(bas, cur) if cur else (None, None, None)
        summ["paired_vs_baseline"][n] = d
    return summ


def write_report(results: dict, outdir: str, title: str = "Real-data evaluation") -> str:
    os.makedirs(outdir, exist_ok=True)
    s, m = summarize(results), results["meta"]
    json.dump({"results": results, "summary": s}, open(f"{outdir}/report.json", "w"), indent=1)
    f = lambda t: "–" if t[0] is None else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    base = list(results["configs"])[0]
    md = [f"# {title}", "",
          f"embedder `{m['embedder']}` · generator `{m['llm']}` · top_k {m['top_k']} · chunk {m['chunk_tokens']} tokens · "
          f"judge {'LLM' if m['judge'] else 'offline word-match proxy'} · **{m['n_questions']} questions** "
          f"({', '.join(f'{k}: {v}' for k, v in m['type_counts'].items() if v)})", "",
          "Values are mean [95% bootstrap CI over questions]. With few questions the intervals are wide: "
          "differences between configs are only meaningful when the paired-difference interval below excludes 0.", "",
          f"| config | evidence hit@{m['top_k']} | MRR | answer correct ({'judge' if m['judge'] else 'proxy'}) | citation top-1 | correct abstain | p50 / p95 ms | $/query | tokens/query |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, c in s["configs"].items():
        md.append(f"| {n} | {f(c['evidence_hit'])} | {f(c['mrr'])} | {f(c['answer_correct'])} | {f(c['cite_top1'])} | "
                  f"{f(c['correct_abstain'])} | {c['p50_ms']} / {c['p95_ms']} | {c['usd_per_query']} | {c['tokens_per_query']} |")
    md += ["", f"### Paired difference vs `{base}` (mean change [95% CI]; * = interval excludes 0)", "",
           "| config | Δ evidence hit | Δ answer correct |", "|---|---|---|"]
    star = lambda t: "" if t[0] is None or t[1] <= 0 <= t[2] else " *"
    for n, d in s["paired_vs_baseline"].items():
        md.append(f"| {n} | {f(d['evidence_hit'])}{star(d['evidence_hit'])} | {f(d['answer_correct'])}{star(d['answer_correct'])} |")
    md += ["", "### Evidence hit by question type", "", "| config | " + " | ".join(t for t in TYPES if t != "unanswerable") + " |",
           "|---|" + "---|" * 4]
    for n, bt in s["by_type"].items():
        md.append(f"| {n} | " + " | ".join("–" if v is None else str(v) for v in bt.values()) + " |")
    ov = m["mean_question_evidence_overlap"]
    md += ["", f"**Bias check.** Mean word overlap between questions and their evidence quotes is **{ov}**. "
           + ("This is high: the questions largely reuse the document's wording, which favours keyword search (BM25/hybrid) "
              "over semantic retrieval. Add more hand-written paraphrased questions before drawing conclusions."
              if ov > 0.45 else "That is moderate/low, so keyword matching is not trivially favoured.")]
    open(f"{outdir}/report.md", "w").write("\n".join(md) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(s["configs"])
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for off, (key, lab, col) in enumerate([("evidence_hit", f"evidence hit@{m['top_k']}", "#2f6fed"),
                                               ("answer_correct", "answer correct", "#c27a00")]):
            mu = [s["configs"][n][key][0] or 0 for n in names]
            lo = [mu[i] - (s["configs"][n][key][1] or 0) for i, n in enumerate(names)]
            hi = [(s["configs"][n][key][2] or 0) - mu[i] for i, n in enumerate(names)]
            ax.bar([i + (off - .5) * .38 for i in range(len(names))], mu, .38, yerr=[lo, hi], capsize=3, color=col, label=lab)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace("+", "+\n") for n in names], fontsize=8)
        ax.set_ylim(0, 1.25); ax.set_yticks([0, .25, .5, .75, 1]); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center"); ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{title} (95% bootstrap CIs, n={m['n_questions']})", fontsize=10)
        fig.tight_layout(); fig.savefig(f"{outdir}/report.png", dpi=130); plt.close(fig)
    except Exception:
        pass
    return f"{outdir}/report.md"
