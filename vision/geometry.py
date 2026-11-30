"""Géométrie : calibration par homographie (image -> sol en mètres), zones et lignes."""
from __future__ import annotations

import cv2
import numpy as np

from .config import CalibrationConfig


class GroundCalibration:
    """Passe des pixels de l'image d'analyse aux mètres au sol."""

    def __init__(self, cfg: CalibrationConfig):
        src = np.float32(cfg.image_points)
        dst = np.float32(cfg.world_points)
        method = 0 if len(src) == 4 else cv2.RANSAC
        self.H, _ = cv2.findHomography(src, dst, method)
        if self.H is None:
            raise ValueError("homographie impossible : points alignés ou dégénérés")
        self.reprojection_error_m = float(np.linalg.norm(self.to_ground(src) - dst, axis=1).mean())

    def to_ground(self, pts) -> np.ndarray:
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def side(p1, p2, pt) -> bool:
    """Côté d'un point par rapport à la droite p1->p2 (demi-plan semi-ouvert)."""
    return _cross(p1, p2, pt) >= 0


def crosses(a, b, p1, p2) -> bool:
    """Le déplacement a->b franchit-il le segment p1-p2 ? (un point posé sur la ligne compte une fois)"""
    if side(p1, p2, a) == side(p1, p2, b):
        return False
    return _cross(a, b, p1) * _cross(a, b, p2) <= 0


class Polygon:
    def __init__(self, pts):
        self.pts = np.array(pts, np.float32)
        self.area = float(cv2.contourArea(self.pts))

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.pts, (float(x), float(y)), False) >= 0
