"""Query logging (SQLite + optional JSONL) and aggregate reporting for latency / cost / quality."""
from __future__ import annotations
import json
import sqlite3
import statistics as st
import time
from contextlib import contextmanager


class Timer:
    def __init__(self):
        self.ms: dict[str, float] = {}

    @contextmanager
    def span(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round((time.perf_counter() - t) * 1000, 2)


class QueryLog:
    def __init__(self, db_path: str, jsonl_path: str | None = None):
        self.db = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
        self.jsonl = jsonl_path
        self.db.execute("""CREATE TABLE IF NOT EXISTS query_log(
            id INTEGER PRIMARY KEY, ts REAL, question TEXT, answer TEXT, model TEXT,
            embed_ms REAL, search_ms REAL, generate_ms REAL, total_ms REAL,
            embed_tokens INTEGER, input_tokens INTEGER, output_tokens INTEGER, judge_tokens INTEGER, cost_usd REAL,
            top_score REAL, groundedness REAL, abstained INTEGER, flags TEXT,
            judge_faithfulness REAL, judge_relevance REAL, feedback INTEGER, retrieved TEXT)""")
        have = {r[1] for r in self.db.execute("PRAGMA table_info(query_log)")}
        for col, typ in [("rewrite_ms", "REAL"), ("rerank_ms", "REAL"), ("cite_ms", "REAL"), ("aux_in", "INTEGER"),
                         ("aux_out", "INTEGER"), ("citation_precision", "REAL"), ("n_unsupported", "INTEGER"),
                         ("feedback_comment", "TEXT"), ("rewritten", "TEXT")]:
            if col not in have:
                self.db.execute(f"ALTER TABLE query_log ADD COLUMN {col} {typ}")
        self.db.commit()

    def write(self, r: dict) -> int:
        q, c = r["quality"], r["cost"]
        j = r.get("judge") or {}
        cur = self.db.execute(
            "INSERT INTO query_log(ts,question,answer,model,embed_ms,search_ms,generate_ms,total_ms,embed_tokens,"
            "input_tokens,output_tokens,judge_tokens,cost_usd,top_score,groundedness,abstained,flags,"
            "judge_faithfulness,judge_relevance,retrieved,rewrite_ms,rerank_ms,cite_ms,aux_in,aux_out,"
            "citation_precision,n_unsupported,rewritten) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), r["question"], r["answer"], r["model"], r["latency_ms"]["embed"], r["latency_ms"]["search"],
             r["latency_ms"]["generate"], r["latency_ms"]["total"], c["embed_tokens"], c["input_tokens"],
             c["output_tokens"], c["judge_tokens"], c["usd"], q["top_score"], q["groundedness"], int(q["abstained"]),
             ",".join(q["flags"]), j.get("faithfulness"), j.get("relevance"),
             json.dumps([{k: v for k, v in x.items() if k != "text"} for x in r["retrieved"]]),
             r["latency_ms"].get("rewrite", 0), r["latency_ms"].get("rerank", 0), r["latency_ms"].get("cite", 0),
             c.get("aux_input_tokens", 0), c.get("aux_output_tokens", 0),
             (r.get("citation_info") or {}).get("precision"), len((r.get("citation_info") or {}).get("unsupported", [])),
             r.get("trace", {}).get("rewritten")))
        self.db.commit()
        if self.jsonl:
            with open(self.jsonl, "a") as f:
                f.write(json.dumps({"id": cur.lastrowid, **{k: v for k, v in r.items() if k != "retrieved"},
                                    "retrieved": [{k: v for k, v in x.items() if k != "text"} for x in r["retrieved"]]}) + "\n")
        return cur.lastrowid

    def recent(self, n: int = 40) -> list[dict]:
        cur = self.db.execute("SELECT id, total_ms, cost_usd, groundedness, abstained, flags, feedback "
                              "FROM query_log ORDER BY id DESC LIMIT ?", (n,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in reversed(cur.fetchall())]

    def feedback(self, query_id: int, thumbs_up: bool, comment: str | None = None) -> bool:
        n = self.db.execute("UPDATE query_log SET feedback=?, feedback_comment=? WHERE id=?",
                            (1 if thumbs_up else -1, (comment or "")[:500] or None, query_id)).rowcount
        self.db.commit()
        return n > 0

    def history(self, limit: int = 50) -> list[dict]:
        cur = self.db.execute(
            "SELECT id, ts, question, answer, feedback, feedback_comment, flags, total_ms, cost_usd, abstained "
            "FROM query_log ORDER BY id DESC LIMIT ?", (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def report(self, last_n: int = 1000) -> dict:
        self.db.row_factory = sqlite3.Row
        rows = [dict(r) for r in self.db.execute("SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (last_n,))]
        self.db.row_factory = None
        if not rows:
            return {"queries": 0}

        def pct(vals, p):
            v = sorted(vals)
            return round(v[min(len(v) - 1, int(p / 100 * len(v)))], 1)

        def avg(key):
            v = [r[key] for r in rows if r[key] is not None]
            return round(st.mean(v), 3) if v else None

        tot = [r["total_ms"] for r in rows]
        gen = [r["generate_ms"] for r in rows]
        fb = [r["feedback"] for r in rows if r["feedback"]]
        flagged = [r for r in rows if r["flags"]]
        flag_counts: dict[str, int] = {}
        for r in flagged:
            for f in r["flags"].split(","):
                flag_counts[f] = flag_counts.get(f, 0) + 1
        return {
            "queries": len(rows),
            "latency_ms": {"p50": pct(tot, 50), "p95": pct(tot, 95), "max": max(tot),
                           "generate_p50": pct(gen, 50), "embed_avg": avg("embed_ms"), "search_avg": avg("search_ms"),
                           "rewrite_avg": avg("rewrite_ms"), "rerank_avg": avg("rerank_ms"), "cite_avg": avg("cite_ms")},
            "tokens": {"input": sum(r["input_tokens"] for r in rows), "output": sum(r["output_tokens"] for r in rows),
                       "embed": sum(r["embed_tokens"] for r in rows),
                       "aux": sum((r["aux_in"] or 0) + (r["aux_out"] or 0) for r in rows)},
            "cost_usd": {"total": round(sum(r["cost_usd"] for r in rows), 5),
                         "per_query": round(sum(r["cost_usd"] for r in rows) / len(rows), 6)},
            "quality": {"avg_top_score": avg("top_score"), "avg_groundedness": avg("groundedness"),
                        "abstain_rate": round(sum(r["abstained"] for r in rows) / len(rows), 3),
                        "flagged_rate": round(len(flagged) / len(rows), 3), "flag_counts": flag_counts,
                        "avg_citation_precision": avg("citation_precision"),
                        "unsupported_sentence_rate": round(sum(1 for r in rows if (r["n_unsupported"] or 0) > 0) / len(rows), 3),
                        "avg_judge_faithfulness": avg("judge_faithfulness"),
                        "avg_judge_relevance": avg("judge_relevance"),
                        "thumbs_up_rate": round(sum(f > 0 for f in fb) / len(fb), 3) if fb else None},
        }
