"""HTTP load test for the docqa server (stdlib only). Measures throughput, latency percentiles and error rates at
different numbers of concurrent users, each with their own private workspace.

Local, self-contained (starts a server on a free port with a throwaway data dir):
    python bench/perf/load_test.py --users 1 10 30 --duration 15
Against a deployed instance (creates temporary users with your admin token):
    python bench/perf/load_test.py --url https://my-docqa.fly.dev --admin-token $ADMIN --users 1 5 10 --duration 20

Notes
  * The load generator and a local server compete for the same CPU, so local numbers are pessimistic.
  * The default per-user rate limit (30/min) would dominate the result, so the local server is started with a high
    limit. Pass --rate-per-min 30 to see how the limiter behaves (429s are counted separately from errors).
  * With the offline extractive answerer there is no LLM wait: this measures your server + retrieval. For an
    end-to-end number set DOCQA_LLM=anthropic on the server (costs money: keep --duration short).
"""
from __future__ import annotations
import argparse, http.client, json, os, platform, random, socket, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = [json.loads(l)["question"] for l in (ROOT / "eval_set.jsonl").read_text().splitlines() if l.strip()] or \
    ["How quickly are refunds processed?"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base):
        u = urlparse(base)
        self.https, self.host, self.port = u.scheme == "https", u.hostname, u.port or (443 if u.scheme == "https" else 80)

    def request(self, method, path, body=None, headers=None, timeout=60):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        c = cls(self.host, self.port, timeout=timeout)
        try:
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            data = r.read()
            return r.status, data
        finally:
            c.close()


def make_user(cl, admin, name):
    st, d = cl.request("POST", "/api/admin/users", json.dumps({"name": name}).encode(), {"X-Admin-Token": admin})
    if st != 200:
        sys.exit(f"could not create user ({st}): {d[:200]!r}. Is the admin token right?")
    tok = json.loads(d)["token"]
    for f in sorted((ROOT / "sample_docs").glob("*")):
        st, d = cl.request("POST", f"/api/upload?name={f.name}", f.read_bytes(), {"X-Token": tok})
        if st != 200:
            sys.exit(f"upload failed ({st}): {d[:200]!r}")
    return tok


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))] * 1000, 1) if xs else None


def run_level(cl, admin, users, duration):
    tokens = [make_user(cl, admin, f"load-{users}-{i}") for i in range(users)]
    results, lock, stop = [], threading.Lock(), time.time() + duration

    def worker(tok):
        rng, mine = random.Random(), []
        while time.time() < stop:
            t = time.perf_counter()
            try:
                st, _ = cl.request("POST", "/api/ask", json.dumps({"question": rng.choice(QUESTIONS)}).encode(),
                                   {"X-Token": tok})
            except Exception:
                st = 0                                       # connection error / timeout
            mine.append((time.perf_counter() - t, st))
        with lock:
            results.extend(mine)

    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(t,)) for t in tokens]
    [t.start() for t in threads]
    [t.join() for t in threads]
    wall = time.time() - t0
    ok = [l for l, s in results if s == 200]
    codes = {}
    for _, s in results:
        codes[s] = codes.get(s, 0) + 1
    n = len(results)
    return {"users": users, "requests": n, "rps": round(n / wall, 1), "ok": len(ok),
            "p50_ms": pct(ok, .5), "p95_ms": pct(ok, .95), "p99_ms": pct(ok, .99), "max_ms": pct(ok, 1.0),
            "rate_limited_429": codes.get(429, 0), "unavailable_503": codes.get(503, 0),
            "errors_5xx_or_conn": sum(c for s, c in codes.items() if s == 0 or s >= 500 and s != 503),
            "status_counts": codes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, nargs="+", default=[1, 10, 30])
    ap.add_argument("--duration", type=int, default=15, help="seconds per concurrency level")
    ap.add_argument("--url", help="existing server; omit to start a local one")
    ap.add_argument("--admin-token", default=os.getenv("DOCQA_ADMIN_TOKEN", ""))
    ap.add_argument("--rate-per-min", type=int, default=100000, help="per-user rate limit of the LOCAL server")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "load.json"))
    a = ap.parse_args()

    proc = None
    if a.url:
        base, admin = a.url.rstrip("/"), a.admin_token
        if not admin:
            sys.exit("--admin-token (or DOCQA_ADMIN_TOKEN) is required with --url")
    else:
        port, admin = free_port(), "bench-admin"
        env = {**os.environ, "PORT": str(port), "DOCQA_ADMIN_TOKEN": admin, "DOCQA_DATA": tempfile.mkdtemp(),
               "DOCQA_RATE_PER_MIN": str(a.rate_per_min), "DOCQA_LLM": os.getenv("DOCQA_LLM", "extractive"),
               "DOCQA_EMBEDDER": os.getenv("DOCQA_EMBEDDER", "hashing"), "DOCQA_JUDGE_RATE": "0"}
        proc = subprocess.Popen([sys.executable, "-m", "docqa.server"], cwd=str(ROOT), env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):                                 # wait for /healthz
            try:
                if Client(base).request("GET", "/healthz", timeout=1)[0] == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            proc.kill()
            sys.exit("local server did not start")
    cl = Client(base)
    rows = []
    try:
        for u in a.users:
            print(f"... {u} concurrent users for {a.duration}s", flush=True)
            rows.append(run_level(cl, admin, u, a.duration))
    finally:
        if proc:
            proc.terminate()
    hdr = ["users", "requests", "rps", "p50_ms", "p95_ms", "p99_ms", "max_ms", "rate_limited_429", "unavailable_503",
           "errors_5xx_or_conn"]
    print("\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(str(r[h]) for h in hdr) + " |")
    meta = {"date": time.strftime("%Y-%m-%d"), "target": a.url or "local subprocess", "python": platform.python_version(),
            "machine": platform.platform(), "cpus": os.cpu_count(), "duration_s": a.duration,
            "llm": os.getenv("DOCQA_LLM", "extractive") if not a.url else "server-side setting"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
