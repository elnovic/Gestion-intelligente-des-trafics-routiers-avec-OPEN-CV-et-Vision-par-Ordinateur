"""Publication des mesures, événements et santé (décision D4).

Redis Streams si ``publish.redis_url`` est renseigné et joignable ; sinon (ou en plus)
fichiers JSON Lines par caméra :  ``<jsonl_dir>/<camera_id>/{measures,events,health}.jsonl``.
Chaque ligne : ``{"kind": ..., "data": {...}}``. L'interface lit l'un ou l'autre.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from ..config import PublishCfg

log = logging.getLogger(__name__)

STREAM_MEASURES = "trafic:measures"
STREAM_EVENTS = "trafic:events"
STREAM_HEALTH = "trafic:health"


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


class Publisher:
    def __init__(self, camera_id: str, cfg: PublishCfg):
        self.camera_id = camera_id
        self.cfg = cfg
        self.dir = Path(cfg.jsonl_dir) / camera_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.redis = None
        if cfg.redis_url:
            try:
                import redis
                self.redis = redis.Redis.from_url(cfg.redis_url, socket_timeout=2)
                self.redis.ping()
                log.info("[%s] publication Redis active (%s)", camera_id, cfg.redis_url)
            except Exception as exc:
                log.warning("[%s] Redis indisponible (%s) : repli sur JSON Lines", camera_id, exc)
                self.redis = None

    def _emit(self, stream: str, fname: str, kind: str, data: Dict[str, Any]) -> None:
        line = json.dumps({"kind": kind, "data": data}, ensure_ascii=False, default=_default)
        with self._lock:
            with (self.dir / fname).open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        if self.redis is not None:
            try:
                self.redis.xadd(stream, {"camera_id": self.camera_id, "kind": kind, "json": line},
                                maxlen=100_000, approximate=True)
            except Exception as exc:
                log.warning("[%s] écriture Redis échouée : %s", self.camera_id, exc)

    def measures(self, data: Dict[str, Any]) -> None:
        self._emit(STREAM_MEASURES, "measures.jsonl", "measures", data)

    def event(self, data: Dict[str, Any]) -> None:
        self._emit(STREAM_EVENTS, "events.jsonl", "event", data)

    def evidence_ready(self, event_id: str, evidence: Dict[str, Any]) -> None:
        self._emit(STREAM_EVENTS, "events.jsonl", "evidence",
                   {"event_id": event_id, "camera_id": self.camera_id, "evidence": evidence})

    def passage(self, data: Dict[str, Any]) -> None:
        self._emit(STREAM_EVENTS, "passages.jsonl", "passage", data)

    def health(self, data: Dict[str, Any]) -> None:
        self._emit(STREAM_HEALTH, "health.jsonl", "health", data)

    def live(self, image: np.ndarray) -> None:
        """Dernière image annotée (cadres, pistes, lignes ; plaques floutées) pour l'aperçu web."""
        tmp = self.dir / "live.tmp.jpg"
        cv2.imwrite(str(tmp), image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        try:
            tmp.replace(self.dir / "live.jpg")
        except OSError:      # fichier en cours de lecture sous Windows : image suivante
            pass

    def snapshot(self, image: np.ndarray) -> None:
        """Image d'analyse (floutée) pour l'interface : tableau de bord et calibration."""
        tmp = self.dir / "snapshot.tmp.jpg"
        cv2.imwrite(str(tmp), image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        try:
            tmp.replace(self.dir / "snapshot.jpg")
        except OSError:
            pass
