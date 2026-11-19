"""User registry. Tokens are random 192-bit secrets, stored only as SHA-256 hashes (shown once at creation)."""
from __future__ import annotations
import hashlib
import re
import secrets
import sqlite3
import threading
import time

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class UserRegistry:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._lock = threading.Lock()   # one shared connection: serialise access across server threads
        self.db.execute("""CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, name TEXT, token_hash TEXT UNIQUE,
                           created_at REAL, last_seen REAL)""")
        self.db.commit()

    def create(self, name: str) -> dict:
        name = name.strip()[:60]
        if not name:
            raise ValueError("name required")
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:20] or "user"
        uid, token = f"{slug}-{secrets.token_hex(3)}", "dq_" + secrets.token_urlsafe(24)
        with self._lock:
            self.db.execute("INSERT INTO users VALUES(?,?,?,?,NULL)", (uid, name, hash_token(token), time.time()))
            self.db.commit()
        return {"id": uid, "name": name, "token": token}

    def authenticate(self, token: str) -> dict | None:
        if not token:
            return None
        with self._lock:
            r = self.db.execute("SELECT id, name FROM users WHERE token_hash=?", (hash_token(token),)).fetchone()
            if not r:
                return None
            self.db.execute("UPDATE users SET last_seen=? WHERE id=?", (time.time(), r[0]))
            self.db.commit()
        return {"id": r[0], "name": r[1]}

    def rotate(self, uid: str) -> str | None:
        token = "dq_" + secrets.token_urlsafe(24)
        with self._lock:
            n = self.db.execute("UPDATE users SET token_hash=? WHERE id=?", (hash_token(token), uid)).rowcount
            self.db.commit()
        return token if n else None

    def delete(self, uid: str) -> bool:
        with self._lock:
            n = self.db.execute("DELETE FROM users WHERE id=?", (uid,)).rowcount
            self.db.commit()
        return n > 0

    def list(self) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT id, name, created_at, last_seen FROM users ORDER BY created_at").fetchall()
        return [{"id": r[0], "name": r[1], "created_at": r[2], "last_seen": r[3]} for r in rows]

    def count(self) -> int:
        with self._lock:
            return self.db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
