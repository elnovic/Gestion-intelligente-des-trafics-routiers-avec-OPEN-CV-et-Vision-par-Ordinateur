from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque

import numpy as np


@dataclass
class Detection:
    """Une détection dans une image : boîte (x1, y1, x2, y2) en pixels."""

    bbox: np.ndarray
    conf: float = 1.0
    cls: str = "vehicle"

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class Track:
    """Un véhicule suivi dans le temps."""

    id: int
    bbox: np.ndarray
    cls: str = "vehicle"
    conf: float = 1.0
    hits: int = 1
    misses: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    # historique (t, cx, cy) du point de référence (bas-centre de la boîte)
    history: deque = field(default_factory=lambda: deque(maxlen=60))
    speed_kmh: float | None = None

    @property
    def anchor(self) -> tuple[float, float]:
        """Bas-centre de la boîte : le point au contact de la route."""
        x1, y1, x2, y2 = self.bbox
        return (float((x1 + x2) / 2), float(y2))

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (float((x1 + x2) / 2), float((y1 + y2) / 2))

    def point(self, anchor: str = "bottom") -> tuple[float, float]:
        """'bottom' pour une caméra en perspective, 'center' pour une vue zénithale."""
        return self.center if anchor == "center" else self.anchor
