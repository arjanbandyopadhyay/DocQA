"""One isolated workspace per user: own SQLite file (index + query log + feedback), own uploads folder.
Isolation is structural (separate files), not a WHERE clause that someone could forget. The embedder and LLM
client are shared across users because they are stateless/heavy."""
from __future__ import annotations
import dataclasses
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from .config import Config
from .embeddings import make_embedder
from .generate import make_llm
from .pipeline import DocQA
from .users import ID_RE


class Workspace:
    def __init__(self, uid: str, root: Path, qa: DocQA):
        self.id, self.dir, self.qa = uid, root, qa
        self.uploads = root / "uploads"
        self.lock = threading.RLock()

    def uploads_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.uploads.glob("*") if f.is_file())


class WorkspaceManager:
    def __init__(self, data: Path, base_cfg: Config, max_open: int = 32, bootstrap: str | None = None):
        self.root = data / "users"
        self.root.mkdir(parents=True, exist_ok=True)
        self.base, self.max_open, self.bootstrap = base_cfg, max_open, bootstrap
        self.embedder = make_embedder(base_cfg.embedder)       # shared
        self.llm = make_llm(base_cfg.llm, base_cfg.llm_model)  # shared
        self._open: OrderedDict[str, Workspace] = OrderedDict()
        self._mx = threading.Lock()

    def path_for(self, uid: str) -> Path:
        if not ID_RE.match(uid):
            raise ValueError("invalid user id")
        return self.root / uid

    def get(self, uid: str) -> Workspace:
        with self._mx:
            ws = self._open.get(uid)
            if ws:
                self._open.move_to_end(uid)
                return ws
            d = self.path_for(uid)
            (d / "uploads").mkdir(parents=True, exist_ok=True)
            cfg = dataclasses.replace(self.base, db_path=str(d / "docqa.db"), jsonl_log=str(d / "queries.jsonl"))
            ws = Workspace(uid, d, DocQA(cfg, embedder=self.embedder, llm=self.llm))
            if self.bootstrap and Path(self.bootstrap).exists() and ws.qa.store.stats()["docs"] == 0:
                ws.qa.ingest(self.bootstrap)
            self._open[uid] = ws
            while len(self._open) > self.max_open:      # evict least-recently-used idle workspace
                for k, v in list(self._open.items()):
                    if k != uid and v.lock.acquire(blocking=False):
                        v.qa.close()
                        v.lock.release()
                        del self._open[k]
                        break
                else:
                    break
            return ws

    def purge(self, uid: str) -> None:
        """Close and delete everything a user owns (index, uploads, logs)."""
        d = self.path_for(uid)
        with self._mx:
            ws = self._open.pop(uid, None)
        if ws:
            with ws.lock:
                ws.qa.close()
        shutil.rmtree(d, ignore_errors=True)
