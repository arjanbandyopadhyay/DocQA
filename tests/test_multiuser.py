import json, os, sys, tempfile, threading, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from docqa import Config
from docqa.server import App, make_handler


def start(**kw):
    app = App(tempfile.mkdtemp(), cfg=Config(jsonl_log=None), **kw)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def call(path, body=None, raw=None, tok=None, adm=None, method=None):
        h = {**({"X-Token": tok} if tok else {}), **({"X-Admin-Token": adm} if adm else {})}
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=h, method=method)))
        except urllib.error.HTTPError as e:
            return {"HTTP": e.code}
    return app, srv, call


def test_isolation_between_users():
    app, srv, call = start(admin_token="adm")
    a = call("/api/admin/users", {"name": "Alice"}, adm="adm")
    b = call("/api/admin/users", {"name": "Bob"}, adm="adm")
    call("/api/upload?name=vault.txt", raw=b"The vault code is 4821 and rotates every 30 days.", tok=a["token"])
    call("/api/upload?name=menu.txt", raw=b"Lunch on Fridays is lasagna with salad.", tok=b["token"])
    assert [d["source"].endswith("vault.txt") for d in call("/api/docs", tok=a["token"])["docs"]] == [True]
    assert [d["source"].endswith("menu.txt") for d in call("/api/docs", tok=b["token"])["docs"]] == [True]
    ra = call("/api/ask", {"question": "What is the vault code?"}, tok=a["token"])
    rb = call("/api/ask", {"question": "What is the vault code?"}, tok=b["token"])
    assert "4821" in ra["answer"] and "4821" not in json.dumps(rb)
    # separate feedback histories: same query_id (1) exists in both logs but writes only touch the caller's
    assert call("/api/feedback", {"query_id": ra["query_id"], "up": True}, tok=a["token"])["ok"]
    assert call("/api/feedback", {"query_id": rb["query_id"], "up": False, "comment": "wrong"}, tok=b["token"])["ok"]
    ha = call("/api/history", tok=a["token"])["history"]; hb = call("/api/history", tok=b["token"])["history"]
    assert ha[0]["feedback"] == 1 and hb[0]["feedback"] == -1 and hb[0]["feedback_comment"] == "wrong"
    assert call("/api/feedback", {"query_id": 999, "up": True}, tok=a["token"])["HTTP"] == 404
    assert app.workspaces.path_for(a["id"]) != app.workspaces.path_for(b["id"])
    srv.shutdown()


def test_auth_admin_and_purge():
    app, srv, call = start(admin_token="adm")
    assert call("/api/docs")["HTTP"] == 401 and call("/api/docs", tok="dq_wrong")["HTTP"] == 401
    u = call("/api/admin/users", {"name": "Eve"}, adm="adm")
    assert call("/api/admin/users", tok=u["token"])["HTTP"] == 401           # user token is not an admin token
    assert call("/api/admin/users", adm="nope")["HTTP"] == 401
    call("/api/upload?name=x.txt", raw=b"secret plan alpha", tok=u["token"])
    d = app.workspaces.path_for(u["id"])
    assert d.exists()
    new = call("/api/admin/users/rotate", {"id": u["id"]}, adm="adm")["token"]
    assert call("/api/docs", tok=u["token"])["HTTP"] == 401 and "docs" in call("/api/docs", tok=new)
    assert call(f"/api/admin/users?id={u['id']}", adm="adm", method="DELETE")["deleted"]
    assert not d.exists() and call("/api/docs", tok=new)["HTTP"] == 401      # data purged, token dead
    srv.shutdown()


def test_upload_safety_quota_and_delete():
    app, srv, call = start(admin_token="adm", quota_mb=1)
    u = call("/api/admin/users", {"name": "Zed"}, adm="adm")
    r = call("/api/upload?name=../../evil.txt", raw=b"harmless text here", tok=u["token"])
    ws = app.workspaces.get(u["id"])
    assert r["ingested"] == 1 and [p.name for p in ws.uploads.iterdir()] == ["evil.txt"]
    assert not (ws.dir.parent / "evil.txt").exists()
    assert call("/api/upload?name=x.exe", raw=b"MZ", tok=u["token"])["HTTP"] == 400
    assert call("/api/upload?name=big.txt", raw=b"a " * 600_000, tok=u["token"])["HTTP"] == 413   # 1.2MB > 1MB quota
    assert call("/api/docs?name=evil.txt", tok=u["token"], method="DELETE")["deleted"]
    assert call("/api/docs", tok=u["token"])["docs"] == []
    srv.shutdown()


def test_failed_auth_is_rate_limited_and_open_mode_works():
    app, srv, call = start(admin_token="adm")
    codes = [call("/api/docs", tok="guess")["HTTP"] for _ in range(12)]
    assert 429 in codes
    srv.shutdown()
    app2, srv2, call2 = start()                       # open single-user mode (local dev)
    assert call2("/api/me")["id"] == "default" and call2("/api/me")["mode"] == "open"
    srv2.shutdown()
    app3, srv3, call3 = start(legacy_token="shared")  # single shared token
    assert call3("/api/me")["HTTP"] == 401 and call3("/api/me", tok="shared")["id"] == "default"
    srv3.shutdown()
