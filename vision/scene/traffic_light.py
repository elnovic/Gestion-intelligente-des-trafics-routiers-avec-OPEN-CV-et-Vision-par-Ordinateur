"""Lecture de l'état des feux tricolores (BF8).

Le feu est localisé par une ROI fixe (fiche caméra) ou par la détection YOLO la plus
proche d'un point d'ancrage. La couleur est déterminée en HSV puis lissée par vote
majoritaire sur plusieurs images (garde-fou du tableau 12).
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import TrafficLightCfg
from ..types import Detection, TrafficLightState

HSV_RANGES = {
    "red": [((0, 90, 110), (10, 255, 255)), ((165, 90, 110), (180, 255, 255))],
    "yellow": [((15, 90, 110), (35, 255, 255))],
    "green": [((40, 70, 90), (95, 255, 255))],
}


def classify_light(crop: np.ndarray, min_fraction: float = 0.02) -> str:
    if crop is None or crop.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    scores = {}
    for color, ranges in HSV_RANGES.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        scores[color] = float(np.count_nonzero(m)) / m.size
    best = max(scores, key=scores.get)
    return best if scores[best] >= min_fraction else "unknown"


class TrafficLightReader:
    def __init__(self, cfg: TrafficLightCfg, smoothing: int = 5):
        self.cfg = cfg
        self.votes: Deque[str] = deque(maxlen=smoothing)
        self.color = "unknown"
        self.since = 0.0
        self.box: Optional[Tuple[float, float, float, float]] = None

    def _locate(self, lights: List[Detection]) -> Optional[Tuple[int, int, int, int]]:
        if self.cfg.roi is not None:
            x, y, w, h = self.cfg.roi
            return int(x), int(y), int(x + w), int(y + h)
        if not lights or self.cfg.anchor is None:
            return None
        ax, ay = self.cfg.anchor
        best = min(lights, key=lambda d: (((d.box[0] + d.box[2]) / 2 - ax) ** 2 +
                                          ((d.box[1] + d.box[3]) / 2 - ay) ** 2))
        cx, cy = (best.box[0] + best.box[2]) / 2, (best.box[1] + best.box[3]) / 2
        if (cx - ax) ** 2 + (cy - ay) ** 2 > 80 ** 2:
            return None
        return tuple(int(v) for v in best.box)

    def update(self, image: np.ndarray, lights: List[Detection], t: float) -> TrafficLightState:
        box = self._locate(lights)
        raw = "unknown"
        if box is not None:
            x1, y1, x2, y2 = box
            raw = classify_light(image[max(0, y1):y2, max(0, x1):x2])
            self.box = tuple(map(float, box))
        self.votes.append(raw)
        col, n = Counter(self.votes).most_common(1)[0]
        new = col if n > len(self.votes) // 2 else self.color
        if new != self.color:
            self.color, self.since = new, t
        return TrafficLightState(self.cfg.id, self.color, self.since, self.box)

    def red_for(self, t: float) -> float:
        return t - self.since if self.color == "red" else 0.0
