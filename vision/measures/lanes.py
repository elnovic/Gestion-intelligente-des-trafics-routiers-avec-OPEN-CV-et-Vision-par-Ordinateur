"""Géométrie d'une voie : polygone, sens normal de circulation (image et sol), ligne d'arrêt."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import LaneCfg
from ..geometry.calibration import GroundCalibration
from ..geometry.shapes import Polygon, unit


class LaneGeometry:
    def __init__(self, cfg: LaneCfg):
        self.cfg = cfg
        self.id = cfg.id
        self.poly = Polygon(cfg.polygon)
        self.flow_img = unit(np.subtract(cfg.flow[1], cfg.flow[0]))
        self.flow_ground: Optional[np.ndarray] = None
        self.stop_line_ground: Optional[np.ndarray] = None

    def set_calibration(self, cal: Optional[GroundCalibration]) -> None:
        if cal is None:
            self.flow_ground = self.stop_line_ground = None
            return
        g = cal.to_ground(self.cfg.flow)
        self.flow_ground = unit(g[1] - g[0])
        self.stop_line_ground = cal.to_ground(self.cfg.stop_line) if self.cfg.stop_line else None

    def along(self, ground_pt) -> Optional[float]:
        """Distance (m) d'un point au sol à la ligne d'arrêt, comptée vers l'amont."""
        if self.stop_line_ground is None or self.flow_ground is None:
            return None
        mid = self.stop_line_ground.mean(axis=0)
        return float(np.dot(mid - np.asarray(ground_pt), self.flow_ground))
