"""Ingestion des publications du moteur vision (JSON Lines ou Redis Streams) dans l'interface."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, Optional

from .store import Store

log = logging.getLogger(__name__)


class Ingester:
    def __init__(self, store: Store, jsonl_dir: str, redis_url: Optional[str] = None,
                 measures_history_every_s: float = 10.0):
        self.store = store
        self.dir = Path(jsonl_dir)
        self.redis_url = redis_url
        self.every = measures_history_every_s
        self.latest_measures: Dict[str, dict] = {}
        self.latest_health: Dict[str, dict] = {}
        self.health_seen: Dict[str, float] = {}      # heure de réception (le processus peut avoir été arrêté)
        self._last_hist: Dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._redis = None
        self._redis_ids = {"trafic:events": "0-0", "trafic:measures": "$", "trafic:health": "$"}

    # ---------------------------------------------------------------- traitement
    def handle(self, kind: str, data: dict) -> None:
        cid = data.get("camera_id")
        if kind == "event":
            self.store.upsert_event(data)
        elif kind == "evidence":
            self.store.update_evidence(data["event_id"], data["evidence"])
        elif kind == "measures":
            self.latest_measures[cid] = data
            ts = data.get("timestamp", time.time())
            if ts - self._last_hist.get(cid, 0) >= self.every:
                self._last_hist[cid] = ts
                self.store.add_measures(cid, ts, data)
        elif kind == "passage":
            self.store.add_passage(data)
        elif kind == "health":
            self.latest_health[cid] = data
            self.health_seen[cid] = time.time()

    def is_active(self, cid: str, max_age_s: float = 30.0) -> bool:
        """Caméra en cours d'analyse : dernier état « STREAMING » reçu depuis moins de ``max_age_s``."""
        h = self.latest_health.get(cid) or {}
        return h.get("state") == "STREAMING" and time.time() - self.health_seen.get(cid, 0) < max_age_s

    def prime(self) -> None:
        """Au démarrage : relit la dernière mesure et le dernier état publiés de chaque caméra."""
        if not self.dir.exists():
            return
        for kind in ("measures", "health"):
            for path in self.dir.glob(f"*/{kind}.jsonl"):
                with path.open("rb") as fh:
                    fh.seek(0, 2)
                    fh.seek(max(0, fh.tell() - 65536))
                    lines = fh.read().decode("utf-8", "ignore").splitlines()
                for line in reversed(lines):
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    target = self.latest_measures if kind == "measures" else self.latest_health
                    target[msg["data"].get("camera_id", path.parent.name)] = msg["data"]
                    break

    def poll_files(self) -> int:
        n = 0
        if not self.dir.exists():
            return 0
        for path in sorted(self.dir.glob("*/*.jsonl")):
            key = str(path)
            off = self.store.get_offset(key)
            size = path.stat().st_size
            if size < off:          # fichier tronqué ou recréé
                off = 0
            if size == off:
                continue
            with path.open("r", encoding="utf-8") as fh:
                fh.seek(off)
                while True:
                    pos = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    if not line.endswith("\n"):     # ligne en cours d'écriture
                        fh.seek(pos)
                        break
                    try:
                        msg = json.loads(line)
                        self.handle(msg["kind"], msg["data"])
                        n += 1
                    except Exception as exc:
                        log.warning("ligne ignorée dans %s : %s", path, exc)
                self.store.set_offset(key, fh.tell())
        return n

    def poll_redis(self) -> int:
        if self._redis is None:
            import redis
            self._redis = redis.Redis.from_url(self.redis_url)
        res = self._redis.xread(self._redis_ids, count=1000, block=500)
        n = 0
        for stream, entries in res or []:
            s = stream.decode() if isinstance(stream, bytes) else stream
            for eid, fields in entries:
                self._redis_ids[s] = eid
                msg = json.loads(fields[b"json"])
                self.handle(msg["kind"], msg["data"])
                n += 1
        return n

    # ---------------------------------------------------------------- fil
    def start(self) -> "Ingester":
        try:
            self.prime()
        except Exception as exc:
            log.warning("relecture initiale impossible : %s", exc)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ingester")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.redis_url:
                    self.poll_redis()
                else:
                    self.poll_files()
                    self._stop.wait(1.0)
            except Exception as exc:
                log.warning("ingestion : %s", exc)
                self._stop.wait(2.0)
