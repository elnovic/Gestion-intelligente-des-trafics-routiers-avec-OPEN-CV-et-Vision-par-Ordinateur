"""Données échangées dans le moteur vision (tableau 9 du dossier de conception)."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")
CLASS_LABELS_FR = {"car": "voiture", "motorcycle": "moto", "bus": "bus", "truck": "camion",
                   "traffic_light": "feu"}


class SourceState(str, Enum):
    CONNECTING = "CONNECTING"
    STREAMING = "STREAMING"
    DEGRADED = "DEGRADED"
    RECONNECTING = "RECONNECTING"
    OFFLINE = "OFFLINE"
    ENDED = "ENDED"
    STOPPED = "STOPPED"


class AlertStatus(str, Enum):
    NOUVEAU = "NOUVEAU"
    EN_COURS = "EN_COURS"
    CONFIRME = "CONFIRME"
    REJETE = "REJETE"


class EventType(str, Enum):
    SPEEDING = "speeding"
    WRONG_WAY = "wrong_way"
    NO_STOPPING = "no_stopping"
    RED_LIGHT = "red_light"
    STOPPED_VEHICLE = "stopped_vehicle"
    CONGESTION = "congestion"
    CAMERA_MOVED = "camera_moved"
    SOURCE_DEGRADED = "source_degraded"


INFRACTIONS = {EventType.SPEEDING, EventType.WRONG_WAY, EventType.NO_STOPPING, EventType.RED_LIGHT}

EVENT_LABELS_FR = {
    "speeding": "Excès de vitesse", "wrong_way": "Contresens", "no_stopping": "Arrêt interdit",
    "red_light": "Feu rouge grillé", "stopped_vehicle": "Véhicule arrêté",
    "congestion": "Congestion", "camera_moved": "Caméra déplacée",
    "source_degraded": "Source dégradée",
}


@dataclass
class Frame:
    camera_id: str
    index: int
    t: float                      # secondes (temps vidéo en mode fast, horloge en mode live)
    image: np.ndarray             # image d'analyse réduite (≈ 960 px)
    original: np.ndarray          # image originale (preuves, plaques)
    scale: float                  # facteur original / analyse
    wall_time: float = field(default_factory=time.time)


@dataclass
class Detection:
    box: Tuple[float, float, float, float]   # x1, y1, x2, y2 (repère d'analyse)
    cls: str
    conf: float
    track_id: Optional[int] = None

    @property
    def bottom_center(self) -> Tuple[float, float]:
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2.0, y2)


@dataclass
class TrafficLightState:
    light_id: str
    color: str            # red | yellow | green | unknown
    since: float          # instant de début de la couleur courante
    box: Optional[Tuple[float, float, float, float]] = None


@dataclass
class Health:
    camera_id: str
    state: str
    t: float
    fps: float = 0.0
    valid: bool = True
    reasons: List[str] = field(default_factory=list)
    detail: str = ""
    backend: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Event:
    camera_id: str
    type: str
    category: str                  # infraction | incident
    severity: str                  # low | medium | high
    t: float
    track_id: Optional[int] = None
    vehicle_class: Optional[str] = None
    speed_kmh: Optional[float] = None
    zone: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    box: Optional[Tuple[float, float, float, float]] = None
    evidence: Dict[str, Any] = field(default_factory=dict)
    plate: Dict[str, Any] = field(default_factory=lambda: {"status": "not_requested"})
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["box"] is not None:
            d["box"] = [round(float(v), 1) for v in d["box"]]
        if d["speed_kmh"] is not None:
            d["speed_kmh"] = round(float(d["speed_kmh"]), 1)
        return d
