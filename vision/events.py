"""Événements, mesures et santé : modèle de données et publication (Redis ou fichiers JSONL)."""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

INFRACTIONS = {"exces_vitesse", "contresens", "arret_interdit", "feu_rouge"}
INCIDENTS = {"vehicule_arrete", "congestion", "camera_deplacee", "source_degradee"}


@dataclass
class Event:
    type: str
    camera_id: str
    t: float                              # temps vidéo
    wall_time: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    track_id: int | None = None
    vehicle_class: str | None = None
    zone: str | None = None
    speed_kmh: float | None = None
    severity: str = "moyenne"             # faible | moyenne | haute
    details: dict = field(default_factory=dict)
    evidence_clip: str | None = None
    evidence_image: str | None = None
    plate_hmac: str | None = None
    plate_cipher: str | None = None
    plate_status: str | None = None       # lue | non_lue | source_floue | desactivee
    status: str = "NOUVEAU"

    @property
    def category(self) -> str:
        return "infraction" if self.type in INFRACTIONS else "incident"

    def to_dict(self) -> dict:
        return {**asdict(self), "category": self.category}


class Publisher:
    """Publie sur Redis Streams si disponible, sinon dans des fichiers JSONL."""

    STREAMS = {"event": "trafic:events", "metrics": "trafic:metrics", "health": "trafic:health"}

    def __init__(self, redis_url: str | None = None, out_dir: str = "outputs"):
        self.redis = None
        if redis_url:
            try:
                import redis

                self.redis = redis.Redis.from_url(redis_url)
                self.redis.ping()
                log.info("Publication sur Redis %s", redis_url)
            except Exception as e:
                log.warning("Redis indisponible (%s) : publication en fichiers JSONL", e)
                self.redis = None
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files = {}

    def publish(self, kind: str, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False, default=float)
        if self.redis is not None:
            self.redis.xadd(self.STREAMS[kind], {"data": data}, maxlen=100_000, approximate=True)
            return
        f = self._files.get(kind)
        if f is None:
            f = self._files[kind] = open(self.dir / f"{kind}.jsonl", "a", encoding="utf-8")
        f.write(data + "\n")
        f.flush()

    def close(self) -> None:
        for f in self._files.values():
            f.close()
