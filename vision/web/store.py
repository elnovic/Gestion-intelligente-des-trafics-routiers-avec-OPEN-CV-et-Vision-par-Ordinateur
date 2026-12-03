"""Stockage de l'interface : utilisateurs, alertes (états), journal d'audit, historique des mesures."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

RESERVATION_TIMEOUT_S = 15 * 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('operator','admin')), can_view_plates INTEGER NOT NULL DEFAULT 0,
  active INTEGER NOT NULL DEFAULT 1, created_at REAL);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, camera_id TEXT, type TEXT, category TEXT, severity TEXT, ts REAL, t REAL,
  track_id INTEGER, vehicle_class TEXT, speed_kmh REAL, zone TEXT, details TEXT,
  clip TEXT, thumbnail TEXT, evidence_status TEXT,
  plate_status TEXT, plate_ct TEXT, plate_fp TEXT, plate_conf REAL,
  status TEXT NOT NULL DEFAULT 'NOUVEAU', reserved_by TEXT, reserved_at REAL,
  decided_by TEXT, decided_at REAL, comment TEXT);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS ix_events_status ON events(status);
CREATE INDEX IF NOT EXISTS ix_events_fp ON events(plate_fp);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY, ts REAL, username TEXT, action TEXT, event_id TEXT, details TEXT);
CREATE TABLE IF NOT EXISTS measures (
  camera_id TEXT, ts REAL, data TEXT);
CREATE INDEX IF NOT EXISTS ix_measures ON measures(camera_id, ts);
CREATE TABLE IF NOT EXISTS passages (
  id TEXT PRIMARY KEY, camera_id TEXT, ts REAL, t REAL, line TEXT, direction TEXT, direction_sign INTEGER,
  cls TEXT, track_id INTEGER, speed_kmh REAL, plate_status TEXT, plate_conf REAL, plate_ct TEXT,
  plate_fp TEXT, thumb TEXT, vehicle_width_px INTEGER);
CREATE INDEX IF NOT EXISTS ix_passages ON passages(camera_id, ts);
CREATE TABLE IF NOT EXISTS ingest_offsets (path TEXT PRIMARY KEY, offset INTEGER);
"""


class Store:
    def __init__(self, path: str):
        self.path = path
        self._local = threading.local()
        with self.tx() as c:
            c.executescript(SCHEMA)

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            self._local.conn = c
        return c

    @contextmanager
    def tx(self):
        c = self.conn
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise

    # ------------------------------------------------------------------ utilisateurs
    def create_user(self, username: str, password: str, role: str = "operator",
                    can_view_plates: bool = False) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO users(username,pw_hash,role,can_view_plates,created_at) VALUES(?,?,?,?,?)",
                      (username, generate_password_hash(password), role, int(can_view_plates), time.time()))

    def update_user(self, username: str, role: Optional[str] = None, can_view_plates: Optional[bool] = None,
                    active: Optional[bool] = None, password: Optional[str] = None) -> None:
        with self.tx() as c:
            if role:
                c.execute("UPDATE users SET role=? WHERE username=?", (role, username))
            if can_view_plates is not None:
                c.execute("UPDATE users SET can_view_plates=? WHERE username=?", (int(can_view_plates), username))
            if active is not None:
                c.execute("UPDATE users SET active=? WHERE username=?", (int(active), username))
            if password:
                c.execute("UPDATE users SET pw_hash=? WHERE username=?", (generate_password_hash(password), username))

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        r = self.conn.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()
        if r and check_password_hash(r["pw_hash"], password):
            return dict(r)
        return None

    def user(self, username: str) -> Optional[dict]:
        r = self.conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        return dict(r) if r else None

    def users(self) -> List[dict]:
        return [dict(r) for r in self.conn.execute("SELECT id,username,role,can_view_plates,active,created_at "
                                                   "FROM users ORDER BY username")]

    def user_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    # ------------------------------------------------------------------ événements
    def upsert_event(self, e: Dict[str, Any]) -> None:
        plate = e.get("plate") or {}
        ev = e.get("evidence") or {}
        with self.tx() as c:
            c.execute("""INSERT OR IGNORE INTO events(id,camera_id,type,category,severity,ts,t,track_id,
                vehicle_class,speed_kmh,zone,details,clip,thumbnail,evidence_status,plate_status,plate_ct,
                plate_fp,plate_conf) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (e["id"], e["camera_id"], e["type"], e["category"], e["severity"], e["timestamp"], e["t"],
                       e.get("track_id"), e.get("vehicle_class"), e.get("speed_kmh"), e.get("zone"),
                       json.dumps(e.get("details") or {}, ensure_ascii=False), ev.get("clip"),
                       ev.get("thumbnail"), ev.get("status"), plate.get("status"), plate.get("ciphertext"),
                       plate.get("fingerprint"), plate.get("confidence")))

    def update_evidence(self, event_id: str, ev: Dict[str, Any]) -> None:
        with self.tx() as c:
            c.execute("UPDATE events SET evidence_status=?, clip=COALESCE(?,clip), thumbnail=COALESCE(?,thumbnail) "
                      "WHERE id=?", (ev.get("status"), ev.get("clip"), ev.get("thumbnail"), event_id))

    def event(self, event_id: str) -> Optional[dict]:
        r = self.conn.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["details"] = json.loads(d["details"] or "{}")
        return d

    def events(self, status: Optional[str] = None, type_: Optional[str] = None, camera: Optional[str] = None,
               since: Optional[float] = None, until: Optional[float] = None, fingerprint: Optional[str] = None,
               limit: int = 500) -> List[dict]:
        q, args = "SELECT * FROM events WHERE 1=1", []
        for col, val in (("status", status), ("type", type_), ("camera_id", camera), ("plate_fp", fingerprint)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        if since:
            q += " AND ts>=?"
            args.append(since)
        if until:
            q += " AND ts<?"
            args.append(until)
        q += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        out = []
        for r in self.conn.execute(q, args):
            d = dict(r)
            d["details"] = json.loads(d["details"] or "{}")
            out.append(d)
        return out

    def counts_by_status(self) -> Dict[str, int]:
        return {r[0]: r[1] for r in self.conn.execute("SELECT status, COUNT(*) FROM events GROUP BY status")}

    def stats_by_type(self) -> List[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT type, COUNT(*) total, SUM(status='CONFIRME') confirmed, SUM(status='REJETE') rejected, "
            "SUM(status IN ('NOUVEAU','EN_COURS')) pending FROM events GROUP BY type ORDER BY total DESC")]

    # ------------------------------------------------- cycle de vie d'une alerte (figure 8)
    def release_stale(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        with self.tx() as c:
            cur = c.execute("UPDATE events SET status='NOUVEAU', reserved_by=NULL, reserved_at=NULL "
                            "WHERE status='EN_COURS' AND reserved_at < ?", (now - RESERVATION_TIMEOUT_S,))
            return cur.rowcount

    def reserve(self, event_id: str, username: str) -> bool:
        """NOUVEAU -> EN_COURS (réservée à l'opérateur). False si déjà réservée par un autre."""
        with self.tx() as c:
            cur = c.execute("UPDATE events SET status='EN_COURS', reserved_by=?, reserved_at=? "
                            "WHERE id=? AND (status='NOUVEAU' OR (status='EN_COURS' AND reserved_by=?))",
                            (username, time.time(), event_id, username))
            ok = cur.rowcount == 1
        if ok:
            self.audit(username, "reserve", event_id)
        return ok

    def release(self, event_id: str, username: str) -> bool:
        with self.tx() as c:
            cur = c.execute("UPDATE events SET status='NOUVEAU', reserved_by=NULL, reserved_at=NULL "
                            "WHERE id=? AND status='EN_COURS' AND reserved_by=?", (event_id, username))
            ok = cur.rowcount == 1
        if ok:
            self.audit(username, "release", event_id)
        return ok

    def decide(self, event_id: str, username: str, decision: str, comment: str) -> bool:
        status = {"confirm": "CONFIRME", "reject": "REJETE"}[decision]
        with self.tx() as c:
            cur = c.execute("UPDATE events SET status=?, decided_by=?, decided_at=?, comment=? "
                            "WHERE id=? AND status='EN_COURS' AND reserved_by=?",
                            (status, username, time.time(), comment, event_id, username))
            ok = cur.rowcount == 1
        if ok:
            self.audit(username, f"decision:{status}", event_id, comment)
        return ok

    # ------------------------------------------------------------------ audit
    def audit(self, username: str, action: str, event_id: Optional[str] = None, details: str = "") -> None:
        with self.tx() as c:
            c.execute("INSERT INTO audit(ts,username,action,event_id,details) VALUES(?,?,?,?,?)",
                      (time.time(), username, action, event_id, details))

    def audit_log(self, limit: int = 500) -> List[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM audit ORDER BY ts DESC LIMIT ?", (limit,))]

    # ------------------------------------------------------------------ mesures
    def add_measures(self, camera_id: str, ts: float, data: dict) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO measures(camera_id,ts,data) VALUES(?,?,?)",
                      (camera_id, ts, json.dumps(data, ensure_ascii=False)))

    def measures(self, camera_id: Optional[str], since: float, until: Optional[float] = None) -> List[dict]:
        q, args = "SELECT camera_id, ts, data FROM measures WHERE ts>=?", [since]
        if until:
            q += " AND ts<?"
            args.append(until)
        if camera_id:
            q += " AND camera_id=?"
            args.append(camera_id)
        q += " ORDER BY ts"
        return [{"camera_id": r[0], "ts": r[1], **json.loads(r[2])} for r in self.conn.execute(q, args)]

    # ------------------------------------------------------------------ passages
    def add_passage(self, p: dict) -> None:
        pl = p.get("plate") or {}
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO passages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (p["id"], p.get("camera_id"), p.get("ts"), p.get("t"), p.get("line"), p.get("direction"),
                       p.get("direction_sign"), p.get("cls"), p.get("track_id"), p.get("speed_kmh"),
                       pl.get("status"), pl.get("confidence"), pl.get("ciphertext"), pl.get("fingerprint"),
                       p.get("thumb"), p.get("vehicle_width_px")))

    def passages(self, camera: Optional[str] = None, limit: int = 50, since: Optional[float] = None,
                 until: Optional[float] = None) -> List[dict]:
        q, args = "SELECT * FROM passages WHERE 1=1", []
        if camera:
            q += " AND camera_id=?"
            args.append(camera)
        if since:
            q += " AND ts>=?"
            args.append(since)
        if until:
            q += " AND ts<?"
            args.append(until)
        q += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        cur = self.conn.execute(q, args)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def passage(self, pid: str) -> Optional[dict]:
        cur = self.conn.execute("SELECT * FROM passages WHERE id=?", (pid,))
        r = cur.fetchone()
        return dict(zip([d[0] for d in cur.description], r)) if r else None

    # ------------------------------------------------------------------ ingestion
    def get_offset(self, path: str) -> int:
        r = self.conn.execute("SELECT offset FROM ingest_offsets WHERE path=?", (path,)).fetchone()
        return r[0] if r else 0

    def set_offset(self, path: str, offset: int) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO ingest_offsets(path,offset) VALUES(?,?) "
                      "ON CONFLICT(path) DO UPDATE SET offset=excluded.offset", (path, offset))

    # ------------------------------------------------------------------ conservation
    def purge(self, retention_days: int) -> int:
        limit = time.time() - retention_days * 86400
        with self.tx() as c:
            cur = c.execute("UPDATE events SET plate_ct=NULL, plate_fp=NULL, evidence_status='purged' "
                            "WHERE ts < ? AND (plate_ct IS NOT NULL OR evidence_status != 'purged')", (limit,))
            c.execute("DELETE FROM measures WHERE ts < ?", (limit - 365 * 86400,))
            c.execute("UPDATE passages SET plate_ct=NULL, plate_fp=NULL WHERE ts < ? AND plate_ct IS NOT NULL",
                      (limit,))           # RGPD : texte chiffré des plaques effacé après la durée de conservation
            return cur.rowcount
