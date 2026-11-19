"""Regression tests for the server hardening fixes.
The spoofed-header, bad Content-Length, double-response and stalled-client tests reproduce failures I confirmed against
the original server. The rest cover findings from code review (error leakage, registry locking, unbounded tables,
history parsing, connection cap) that were not reproduced as failures first."""
import os, socket, sys, tempfile, threading, time, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from docqa import Config
from docqa.server import App, BoundedServer, MAX_BUCKET_KEYS, make_handler


def boot(server_cls=ThreadingHTTPServer, **kw):
    app = App(tempfile.mkdtemp(), cfg=Config(jsonl_log=None), **kw)
    srv = server_cls(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return app, srv, srv.server_port


def get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        return urllib.request.urlopen(req, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code


def raw_post(port, headers, body=b""):
    """Send a hand-built request so malformed headers reach the server unchanged. Returns (status, responses_seen)."""
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(4)
    head = "POST /api/ask HTTP/1.1\r\nHost: x\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
    s.sendall(head.encode() + body)
    data = b""
    try:
        while True:                                         # read until the server closes the connection
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
    except OSError:
        pass
    finally:
        s.close()
    status = int(data.split()[1]) if data.startswith(b"HTTP/") else None
    return status, data.count(b"HTTP/1.")


def test_spoofed_forwarded_for_cannot_bypass_failed_auth_limit():
    _, srv, port = boot(admin_token="adm")
    codes = [get(port, "/api/docs", {"X-Token": "bad", "X-Forwarded-For": f"9.9.9.{i}"}) for i in range(14)]
    srv.shutdown()
    assert 429 in codes, codes          # the header is ignored by default, so every attempt counts against one client


def test_trusted_proxy_modes_pick_the_right_address():
    app = App(tempfile.mkdtemp(), trust_proxy="0")
    assert app.client_ip({"X-Forwarded-For": "1.1.1.1", "Fly-Client-IP": "2.2.2.2"}, "10.0.0.1") == "10.0.0.1"
    app = App(tempfile.mkdtemp(), trust_proxy="fly")
    assert app.client_ip({"Fly-Client-IP": "2.2.2.2", "X-Forwarded-For": "1.1.1.1"}, "10.0.0.1") == "2.2.2.2"
    assert app.client_ip({"X-Forwarded-For": "1.1.1.1"}, "10.0.0.1") == "10.0.0.1"      # header absent: fall back
    app = App(tempfile.mkdtemp(), trust_proxy="1")
    # the client can prepend fake entries; the entry added by our one trusted proxy is the last one
    assert app.client_ip({"X-Forwarded-For": "6.6.6.6, 7.7.7.7"}, "10.0.0.1") == "7.7.7.7"
    app = App(tempfile.mkdtemp(), trust_proxy="2")
    assert app.client_ip({"X-Forwarded-For": "6.6.6.6, 7.7.7.7, 8.8.8.8"}, "10.0.0.1") == "7.7.7.7"
    assert app.client_ip({"X-Forwarded-For": "8.8.8.8"}, "10.0.0.1") == "10.0.0.1"       # fewer hops than configured


def test_rate_limit_tables_stay_bounded():
    app = App(tempfile.mkdtemp())
    for i in range(MAX_BUCKET_KEYS + 3000):
        app.allow_failed_auth(f"ip-{i}")
    assert len(app._fails) <= MAX_BUCKET_KEYS
    assert app.allow_failed_auth("ip-new")                # still works after eviction


def test_bad_content_length_is_a_400_not_a_hang_or_crash():
    app, srv, port = boot(admin_token="adm")
    tok = app.registry.create("probe")["token"]
    t = time.time()
    neg = raw_post(port, {"X-Token": tok, "Content-Length": "-1"})
    junk = raw_post(port, {"X-Token": tok, "Content-Length": "abc"})
    srv.shutdown()
    assert neg == (400, 1) and junk == (400, 1), (neg, junk)      # exactly ONE response each (it used to send two)
    assert time.time() - t < 3                              # before the fix, -1 blocked until the 4 s client timeout


def test_stalled_client_is_dropped_after_the_socket_timeout():
    app, srv, port = boot(admin_token="adm", socket_timeout=1)
    tok = app.registry.create("probe")["token"]
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(5)
    s.sendall(f"POST /api/ask HTTP/1.1\r\nHost: x\r\nX-Token: {tok}\r\nContent-Length: 100\r\n\r\n".encode())  # body never sent
    t = time.time()
    try:
        data = s.recv(100)          # server closes the connection once its timeout fires
    except OSError:
        data = b"?"
    s.close()
    srv.shutdown()
    assert data == b"" and time.time() - t < 4, (data, time.time() - t)


def test_internal_errors_are_not_leaked_to_the_client():
    app, srv, port = boot(admin_token="adm")
    user = app.registry.create("probe")

    def boom(*a, **k):
        raise RuntimeError("secret-api-key-sk-123 upstream failure")
    app.workspaces.get(user["id"]).qa.ask = boom
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/ask", data=b'{"question": "anything"}',
                                 headers={"X-Token": user["token"]})
    try:
        urllib.request.urlopen(req, timeout=5)
        body, code = "", 200
    except urllib.error.HTTPError as e:
        body, code = e.read().decode(), e.code
    srv.shutdown()
    assert code == 502 and "error_id" in body, (code, body)
    assert "secret-api-key" not in body and "RuntimeError" not in body, body


def test_history_limit_must_be_an_integer():
    app, srv, port = boot(admin_token="adm")
    tok = app.registry.create("probe")["token"]
    bad = get(port, "/api/history?limit=abc", {"X-Token": tok})
    ok = get(port, "/api/history?limit=5", {"X-Token": tok})
    srv.shutdown()
    assert (bad, ok) == (400, 200)


def test_registry_is_safe_under_concurrent_use():
    app = App(tempfile.mkdtemp(), admin_token="adm")
    tokens = [app.registry.create(f"u{i}")["token"] for i in range(4)]
    errors = []

    def hammer():
        try:
            for i in range(150):
                assert app.registry.authenticate(tokens[i % 4]) is not None
                app.registry.list()
        except Exception as e:      # noqa: BLE001 (any failure here is the bug)
            errors.append(repr(e))
    threads = [threading.Thread(target=hammer) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors[:3]


def test_connection_cap_answers_503_instead_of_piling_up_threads():
    app = App(tempfile.mkdtemp(), admin_token="adm", socket_timeout=3)
    srv = BoundedServer(("127.0.0.1", 0), make_handler(app), max_threads=2)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    held = []
    for _ in range(2):                                      # occupy both slots with connections that send nothing
        s = socket.create_connection(("127.0.0.1", port))
        held.append(s)
    time.sleep(0.3)
    third = get(port, "/healthz")
    [s.close() for s in held]
    srv.shutdown()
    assert third == 503, third
