"""Multi-user web server: UI + JSON API. Standard library only.   python -m docqa.server

Auth modes (checked at startup):
  * DOCQA_ADMIN_TOKEN set  -> multi-user. Admin creates users (API or `python -m docqa.admin`); each user gets a
                              personal token and a private workspace (index, uploads, query log, feedback).
  * only DOCQA_TOKEN set   -> single shared user "default" behind one token.
  * neither                -> open single-user mode for local development.
User endpoints (header X-Token): GET /api/me /api/docs /api/stats /api/history, POST /api/ask /api/upload?name=
  /api/feedback, DELETE /api/docs?name=.   Admin endpoints (header X-Admin-Token): GET/POST/DELETE /api/admin/users,
  POST /api/admin/users/rotate.   Public: GET / and /healthz.
Requests for one user are serialised by that user's lock; different users run concurrently."""
from __future__ import annotations
import hmac
import json
import os
import re
import secrets
import threading
import time
import traceback
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import Config
from .loaders import SUPPORTED
from .users import UserRegistry
from .workspaces import WorkspaceManager

INDEX_HTML = (Path(__file__).parent / "static" / "index.html").read_bytes()
MAX_UPLOAD = 5 * 1024 * 1024
DEFAULT_USER = {"id": "default", "name": "default"}
MAX_BUCKET_KEYS = 10_000   # cap on tracked rate-limit keys, so spoofed/rotating clients cannot grow memory


class App:
    def __init__(self, data: Path | str = "data", admin_token: str | None = None, legacy_token: str | None = None,
                 cfg: Config | None = None, rate_per_min: int = 30, quota_mb: int = 50,
                 bootstrap: str | None = None, max_open: int = 32, trust_proxy: str = "0", socket_timeout: float = 15):
        self.data = Path(data)
        self.data.mkdir(parents=True, exist_ok=True)
        self.admin_token, self.legacy_token = admin_token or None, legacy_token or None
        self.rate, self.quota = rate_per_min, quota_mb * 1024 * 1024
        self.registry = UserRegistry(str(self.data / "users.db"))
        self.workspaces = WorkspaceManager(self.data, cfg or Config(), max_open, bootstrap)
        self._hits: dict[str, deque] = defaultdict(deque)
        self._fails: dict[str, deque] = defaultdict(deque)
        self._mx = threading.Lock()
        self.trust_proxy = (trust_proxy or "0").strip().lower()   # "0" | "fly" | N (trusted proxy hops)
        self.socket_timeout = socket_timeout

    @property
    def mode(self) -> str:
        return "multi-user" if self.admin_token else ("shared-token" if self.legacy_token else "open")

    def authenticate(self, token: str) -> dict | None:
        if self.admin_token:
            u = self.registry.authenticate(token)
            if u:
                return u
        if self.legacy_token:
            return DEFAULT_USER if token and hmac.compare_digest(token, self.legacy_token) else None
        if not self.admin_token:
            return DEFAULT_USER  # open mode
        return None

    def client_ip(self, headers, peer: str) -> str:
        """The address used for failed-auth limiting. Forwarding headers are client-controlled unless a trusted
        proxy sets them, so they are ignored by default (DOCQA_TRUST_PROXY=0).
          fly -> use Fly-Client-IP (Fly's proxy overwrites it);  N -> the Nth address from the right of X-Forwarded-For
          (N = number of proxies you control in front of the app)."""
        mode = self.trust_proxy
        if mode == "fly":
            v = (headers.get("Fly-Client-IP") or "").strip()
            if v:
                return v
        elif mode.isdigit() and int(mode) > 0:
            parts = [p.strip() for p in (headers.get("X-Forwarded-For") or "").split(",") if p.strip()]
            if len(parts) >= int(mode):
                return parts[-int(mode)]
        return peer

    def _bucket(self, store, key, limit) -> bool:
        now = time.time()
        with self._mx:
            if len(store) >= MAX_BUCKET_KEYS and key not in store:
                for k in [k for k, q in store.items() if not q or now - q[-1] > 60]:
                    del store[k]
                while len(store) >= MAX_BUCKET_KEYS:     # still full: drop the oldest-tracked key
                    del store[next(iter(store))]
            q = store[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def allow(self, key: str) -> bool:
        return self._bucket(self._hits, key, self.rate)

    def allow_failed_auth(self, ip: str) -> bool:
        return self._bucket(self._fails, ip, 10)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "docqa/2.0"
        timeout = app.socket_timeout   # drop clients that stall mid-request instead of holding a thread forever

        def log_message(self, fmt, *a):
            print(f"{self.address_string()} {fmt % a}")

        # ---- helpers
        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _ip(self):
            return app.client_ip(self.headers, self.client_address[0])

        def _fail(self, code, public_msg, exc):
            """Log the real error server-side; the client only gets a generic message and an id to quote."""
            eid = secrets.token_hex(4)
            print(f"[error {eid}] {self.command} {self.path}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            self._json(code, {"error": public_msg, "error_id": eid})

        def _user(self):
            """Authenticated user dict, or None after sending the error response."""
            u = app.authenticate(self.headers.get("X-Token", ""))
            if not u:
                if not app.allow_failed_auth(self._ip()):
                    self._json(429, {"error": "too many failed attempts, wait a minute"})
                else:
                    self._json(401, {"error": "unauthorized"})
                return None
            if not app.allow(u["id"]):
                self._json(429, {"error": "rate limit exceeded, try again in a minute"})
                return None
            return u

        def _admin(self) -> bool:
            t = self.headers.get("X-Admin-Token", "")
            if not app.admin_token or not t or not hmac.compare_digest(t, app.admin_token):
                if not app.allow_failed_auth(self._ip()):
                    self._json(429, {"error": "too many failed attempts, wait a minute"})
                else:
                    self._json(401, {"error": "admin token required"})
                return False
            return True

        def _body(self, limit):
            raw_len = (self.headers.get("Content-Length") or "").strip()
            try:
                n = int(raw_len) if raw_len else 0
            except ValueError:
                n = -1
            if n < 0:      # read(-1) would block until the client disconnects
                self._json(400, {"error": "invalid Content-Length"})
                return None
            if n > limit:
                self._json(413, {"error": f"body too large (max {limit} bytes)"})
                return None
            return self.rfile.read(n) if n else b""

        def _json_body(self, limit=16_000):
            """Parsed JSON object, or None after the error response has ALREADY been sent (callers must just return)."""
            raw = self._body(limit)
            if raw is None:
                return None
            try:
                d = json.loads(raw or b"{}")
            except Exception:
                self._json(400, {"error": "invalid JSON"})
                return None
            if not isinstance(d, dict):
                self._json(400, {"error": "JSON body must be an object"})
                return None
            return d

        # ---- routes
        def do_GET(self):
            u = urlparse(self.path)
            path, qs = u.path, parse_qs(u.query)
            if path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(INDEX_HTML)))
                self.end_headers()
                self.wfile.write(INDEX_HTML)
            elif path == "/healthz":
                self._json(200, {"ok": True, "mode": app.mode})
            elif path == "/api/admin/users":
                if self._admin():
                    self._json(200, {"users": app.registry.list()})
            elif path.startswith("/api/"):
                user = self._user()
                if not user:
                    return
                ws = app.workspaces.get(user["id"])
                with ws.lock:
                    if path == "/api/me":
                        self._json(200, {**user, "mode": app.mode, "quota_mb": app.quota // 1048576,
                                         "uploads_mb": round(ws.uploads_bytes() / 1048576, 2)})
                    elif path == "/api/docs":
                        self._json(200, {"docs": ws.qa.store.list_docs(), "index": ws.qa.store.stats()})
                    elif path == "/api/history":
                        try:
                            limit = max(1, min(int(qs.get("limit", ["50"])[0]), 200))
                        except ValueError:
                            return self._json(400, {"error": "limit must be an integer"})
                        self._json(200, {"history": ws.qa.log.history(limit)})
                    elif path == "/api/stats":
                        c = ws.qa.cfg
                        self._json(200, {"index": ws.qa.store.stats(), "report": ws.qa.log.report(1000),
                                         "recent": ws.qa.log.recent(40),
                                         "config": {"embedder": c.embedder, "llm": c.llm, "model": ws.qa.llm.model,
                                                    "top_k": c.top_k, "retrieval": c.retrieval,
                                                    "reranker": c.reranker, "rewriter": c.rewriter}})
                    else:
                        self._json(404, {"error": "not found"})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/api/admin/users":
                if not self._admin():
                    return
                d = self._json_body()
                if d is None:
                    return
                try:
                    self._json(200, app.registry.create(str(d.get("name", ""))))
                except ValueError as e:
                    self._json(400, {"error": str(e)})
                return
            if u.path == "/api/admin/users/rotate":
                if not self._admin():
                    return
                d = self._json_body()
                if d is None:
                    return
                tok = app.registry.rotate(str(d.get("id", "")))
                self._json(200 if tok else 404, {"token": tok} if tok else {"error": "no such user"})
                return
            if not u.path.startswith("/api/"):
                return self._json(404, {"error": "not found"})
            user = self._user()
            if not user:
                return
            ws = app.workspaces.get(user["id"])
            if u.path == "/api/ask":
                d = self._json_body()
                if d is None:
                    return
                q = str(d.get("question", "")).strip()
                if not q or len(q) > 1000:
                    return self._json(400, {"error": "question must be 1-1000 characters"})
                hist = [h for h in (d.get("history") or []) if isinstance(h, dict)][-3:]
                try:
                    with ws.lock:
                        self._json(200, ws.qa.ask(q, hist))
                except Exception as e:
                    self._fail(502, "the answer service failed; please try again", e)
            elif u.path == "/api/upload":
                name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(parse_qs(u.query).get("name", [""])[0]).name).lstrip(".")
                if Path(name).suffix.lower() not in SUPPORTED:
                    return self._json(400, {"error": f"unsupported file type; use one of {sorted(SUPPORTED)}"})
                raw = self._body(MAX_UPLOAD)
                if raw is None:
                    return
                dest = ws.uploads / name
                with ws.lock:
                    old = dest.stat().st_size if dest.exists() else 0
                    if ws.uploads_bytes() - old + len(raw) > app.quota:
                        return self._json(413, {"error": f"storage quota of {app.quota // 1048576} MB exceeded"})
                    dest.write_bytes(raw)
                    try:
                        self._json(200, ws.qa.ingest(str(dest)))
                    except Exception as e:
                        self._fail(500, "could not process this file", e)
            elif u.path == "/api/feedback":
                d = self._json_body()
                if d is None:
                    return
                try:
                    with ws.lock:
                        ok = ws.qa.log.feedback(int(d["query_id"]), bool(d["up"]), d.get("comment"))
                    self._json(200 if ok else 404, {"ok": ok})
                except (KeyError, ValueError, TypeError):
                    self._json(400, {"error": "need query_id and up"})
            else:
                self._json(404, {"error": "not found"})

        def do_DELETE(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path == "/api/admin/users":
                if not self._admin():
                    return
                uid = qs.get("id", [""])[0]
                ok = app.registry.delete(uid)
                if ok:
                    app.workspaces.purge(uid)   # removes index, uploads, query log and feedback
                self._json(200 if ok else 404, {"deleted": ok})
            elif u.path == "/api/docs":
                user = self._user()
                if not user:
                    return
                ws = app.workspaces.get(user["id"])
                name = Path(qs.get("name", [""])[0]).name
                with ws.lock:
                    ok = ws.qa.store.delete_doc(str(ws.uploads / name))
                    (ws.uploads / name).unlink(missing_ok=True)
                self._json(200 if ok else 404, {"deleted": ok})
            else:
                self._json(404, {"error": "not found"})

    return Handler


class BoundedServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with a cap on concurrent connections (extra clients get an immediate 503)."""
    daemon_threads = True

    def __init__(self, addr, handler, max_threads: int = 64):
        super().__init__(addr, handler)
        self._slots = threading.BoundedSemaphore(max_threads)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nRetry-After: 5\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def app_from_env() -> App:
    cfg = Config(judge_sample_rate=float(os.getenv("DOCQA_JUDGE_RATE", "0")))
    return App(os.getenv("DOCQA_DATA", "data"), os.getenv("DOCQA_ADMIN_TOKEN"), os.getenv("DOCQA_TOKEN"), cfg,
               int(os.getenv("DOCQA_RATE_PER_MIN", "30")), int(os.getenv("DOCQA_USER_QUOTA_MB", "50")),
               os.getenv("DOCQA_BOOTSTRAP_DIR") or None, trust_proxy=os.getenv("DOCQA_TRUST_PROXY", "0"),
               socket_timeout=float(os.getenv("DOCQA_SOCKET_TIMEOUT", "15")))


def main():
    app = app_from_env()
    port = int(os.getenv("PORT", "8080"))
    if app.mode == "open":
        print("WARNING: no DOCQA_ADMIN_TOKEN / DOCQA_TOKEN set: open single-user mode, do not expose publicly")
    c = app.workspaces.base
    print(f"docqa on :{port} mode={app.mode} embedder={c.embedder} llm={c.llm} retrieval={c.retrieval} "
          f"reranker={c.reranker} rewriter={c.rewriter}")
    BoundedServer(("0.0.0.0", port), make_handler(app),
                  max_threads=int(os.getenv("DOCQA_MAX_THREADS", "64"))).serve_forever()


if __name__ == "__main__":
    main()
