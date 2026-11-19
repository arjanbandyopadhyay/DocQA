"""Scale benchmark: how retrieval latency, memory and re-index cost grow with the number of chunks.

Offline on purpose (hashing embedder + extractive answerer, no network): it isolates YOUR code (numpy search, BM25,
reranker, SQLite loading) from model/API latency, so the numbers are repeatable. Text is synthetic (Zipf-distributed
words) and vectors are random, so this measures speed and memory, NOT retrieval quality.

    python bench/perf/scale_bench.py --sizes 1000 10000 50000
Each size is built in one process and measured in a fresh one, so the memory numbers are not polluted by index
building. Writes bench/results/scale.json. Watch your RAM: memory grows roughly linearly with chunks.
"""
from __future__ import annotations
import argparse, json, os, platform, random, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))], 2) if xs else None


def rss_mb():
    """(current, peak) resident memory in MB (Linux /proc; falls back to peak only)."""
    try:
        d = dict(l.split(":", 1) for l in Path("/proc/self/status").read_text().splitlines() if ":" in l)
        return round(int(d["VmRSS"].split()[0]) / 1024, 1), round(int(d["VmHWM"].split()[0]) / 1024, 1)
    except Exception:
        import resource
        return None, round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def make_cfg(workdir):
    from docqa import Config
    return Config(db_path=os.path.join(workdir, "bench.db"), jsonl_log=None, embedder="hashing", llm="extractive",
                  retrieval="hybrid", reranker="feature", rewriter="rules")


def vocab_and_cum(rng):
    syl = ["ka", "vo", "ri", "men", "tal", "dor", "sun", "pel", "quin", "bar", "lis", "mox", "ter", "fy", "gan", "zil"]
    vocab = sorted({"".join(rng.choices(syl, k=rng.randint(2, 4))) for _ in range(9000)})[:5000]
    cum, tot = [], 0.0
    for r in range(len(vocab)):          # Zipf: a few very common words, a long tail of rare ones
        tot += 1.0 / (r + 1)
        cum.append(tot)
    return vocab, cum


def build(n_chunks: int, workdir: str) -> dict:
    """Phase 1 (own process): create the index on disk and save a few chunk texts to draw questions from."""
    import numpy as np
    from docqa import DocQA
    cfg = make_cfg(workdir)
    rng, nprng = random.Random(7), np.random.default_rng(7)
    vocab, cum = vocab_and_cum(rng)
    qa = DocQA(cfg)
    per_doc, t0, samples = 50, time.perf_counter(), []
    for d in range(0, n_chunks, per_doc):
        m = min(per_doc, n_chunks - d)
        chunks = []
        for i in range(m):
            text = " ".join(rng.choices(vocab, cum_weights=cum, k=150)) + "."
            chunks.append(SimpleNamespace(idx=i, heading=f"Section {i}", text=text, n_tokens=len(text) // 4))
            if len(samples) < 400 and rng.random() < 0.02:
                samples.append(text)
        v = nprng.standard_normal((m, qa.embedder.dim)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        qa.store.replace_doc(f"doc{d // per_doc}.md", f"sha{d}", time.time(), chunks, v, f"Doc {d // per_doc}")
    build_s = time.perf_counter() - t0
    qa.close()
    Path(workdir, "samples.json").write_text(json.dumps(samples or [" ".join(vocab[20:60])]))
    return {"build_s": round(build_s, 1), "db_mb": round(os.path.getsize(cfg.db_path) / 1048576, 1)}


def measure(n_chunks: int, n_queries: int, workdir: str, built: dict) -> dict:
    """Phase 2 (fresh process): cold start, warm queries, cost of one upload, memory."""
    import numpy as np
    from docqa import DocQA
    cfg = make_cfg(workdir)
    rng = random.Random(11)
    vocab, _ = vocab_and_cum(random.Random(7))
    pool = set(vocab[20:900])
    samples = json.loads(Path(workdir, "samples.json").read_text())

    def question():
        words = [w for w in rng.choice(samples).rstrip(".").split() if w in pool] or vocab[20:24]
        return "What is " + " ".join(rng.sample(words, min(4, len(words)))) + "?"

    base_rss = rss_mb()[0]
    # cold start: fresh object, empty caches (what a restart or an evicted workspace pays)
    qa = DocQA(cfg)
    t = time.perf_counter(); qa.store.snapshot(); load_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); qa.retriever.index(); bm25_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); qa.ask(question()); first_ms = (time.perf_counter() - t) * 1000
    # warm queries, per-stage latency from the pipeline's own timers
    lat = {k: [] for k in ("rewrite", "embed", "search", "rerank", "generate", "cite", "total")}
    for _ in range(n_queries):
        r = qa.ask(question())["latency_ms"]
        for k in lat:
            lat[k].append(r.get(k, 0.0))
    # cost of ONE upload: any doc change invalidates the vector snapshot and the BM25 index
    chunk = SimpleNamespace(idx=0, heading="New", text=" ".join(vocab[30:80]) + ".", n_tokens=50)
    vec = np.ones((1, qa.embedder.dim), dtype=np.float32) / (qa.embedder.dim ** 0.5)
    qa.store.replace_doc("new.md", "shaX", time.time(), [chunk], vec, "New")
    t = time.perf_counter(); qa.ask(question()); after_upload_ms = (time.perf_counter() - t) * 1000
    cur, peak = rss_mb()
    return {"chunks": n_chunks, "build_s": built["build_s"], "db_mb": built["db_mb"], "baseline_rss_mb": base_rss,
            "rss_mb": cur, "peak_rss_mb": peak,
            "cold_snapshot_ms": round(load_ms), "cold_bm25_ms": round(bm25_ms), "cold_first_query_ms": round(first_ms),
            "warm_total_p50_ms": pct(lat["total"], .5), "warm_total_p95_ms": pct(lat["total"], .95),
            "warm_search_p50_ms": pct(lat["search"], .5), "warm_rerank_p50_ms": pct(lat["rerank"], .5),
            "warm_embed_p50_ms": pct(lat["embed"], .5), "first_query_after_upload_ms": round(after_upload_ms),
            "queries": n_queries}


def run_size(n_chunks: int, n_queries: int, workdir: str) -> dict:
    me = [sys.executable, __file__]
    b = subprocess.run(me + ["--phase", "build", "--single", str(n_chunks), "--dir", workdir],
                       capture_output=True, text=True, cwd=str(ROOT))
    bl = [l for l in b.stdout.splitlines() if l.startswith("RESULT ")]
    if not bl:
        sys.exit(f"build failed for {n_chunks}: {b.stdout[-300:]} {b.stderr[-1200:]}")
    m = subprocess.run(me + ["--phase", "measure", "--single", str(n_chunks), "--queries", str(n_queries),
                             "--dir", workdir, "--built", bl[0][7:]], capture_output=True, text=True, cwd=str(ROOT))
    ml = [l for l in m.stdout.splitlines() if l.startswith("RESULT ")]
    if not ml:
        sys.exit(f"measure failed for {n_chunks}: {m.stdout[-300:]} {m.stderr[-1200:]}")
    return json.loads(ml[0][7:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000])
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "scale.json"))
    for flag in ("--single", "--phase", "--dir", "--built"):
        ap.add_argument(flag, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.phase == "build":
        print("RESULT " + json.dumps(build(int(a.single), a.dir)))
        return
    if a.phase == "measure":
        print("RESULT " + json.dumps(measure(int(a.single), a.queries, a.dir, json.loads(a.built))))
        return
    rows = []
    for n in a.sizes:
        with tempfile.TemporaryDirectory() as d:
            print(f"... {n} chunks", flush=True)
            rows.append(run_size(n, a.queries, d))
    hdr = ["chunks", "db_mb", "peak_rss_mb", "cold_snapshot_ms", "cold_bm25_ms", "warm_search_p50_ms",
           "warm_rerank_p50_ms", "warm_total_p50_ms", "warm_total_p95_ms", "first_query_after_upload_ms"]
    print("\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(str(r[h]) for h in hdr) + " |")
    meta = {"date": time.strftime("%Y-%m-%d"), "python": platform.python_version(), "machine": platform.platform(),
            "cpus": os.cpu_count(), "note": "synthetic Zipf text, random vectors, offline embedder: speed/memory only"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
