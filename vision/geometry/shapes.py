"""Outils géométriques : polygones, segments, côté d'une ligne, masques."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


class Polygon:
    def __init__(self, pts: Sequence[Sequence[float]]):
        self.pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        self._cnt = self.pts.reshape(-1, 1, 2)
        self.area = float(cv2.contourArea(self._cnt))

    def contains(self, p: Tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self._cnt, (float(p[0]), float(p[1])), False) >= 0

    def mask(self, shape: Tuple[int, int]) -> np.ndarray:
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [self.pts.astype(np.int32)], 255)
        return m


def side_of_line(a, b, p) -> float:
    """> 0 à gauche du segment orienté a->b, < 0 à droite (repère image)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _sgn(v: float) -> int:
    return 1 if v >= 0 else -1          # un point exactement sur la ligne compte du côté « + »


def segments_intersect(p1, p2, q1, q2) -> bool:
    """Le déplacement p1->p2 traverse-t-il le segment q1-q2 ? (cas limites inclus une seule fois)"""
    d1 = _sgn(side_of_line(q1, q2, p1))
    d2 = _sgn(side_of_line(q1, q2, p2))
    d3 = side_of_line(p1, p2, q1)
    d4 = side_of_line(p1, p2, q2)
    return d1 != d2 and d3 * d4 <= 0


def crossing_direction(a, b, prev, cur) -> Optional[int]:
    """+1 / -1 si le déplacement prev->cur franchit le segment a-b, sinon None.

    À l'écran (y vers le bas), pour un segment tracé de gauche à droite, +1 correspond aux
    véhicules qui descendent dans l'image.
    """
    if not segments_intersect(prev, cur, a, b):
        return None
    return _sgn(side_of_line(a, b, cur))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
