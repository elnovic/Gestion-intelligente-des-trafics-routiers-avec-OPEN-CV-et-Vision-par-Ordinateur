"""Mesures par voie (BF5) : véhicules, occupation, file d'attente, vitesse, niveau de trafic."""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from ..config import LevelsCfg
from ..tracking.track_store import Track
from .lanes import LaneGeometry

CLASS_LENGTH_M = {"car": 4.5, "motorcycle": 2.1, "truck": 8.0, "bus": 12.0}
QUEUE_SPEED_KMH = 5.0
QUEUE_SPEED_PX_S = 6.0
QUEUE_MAX_GAP_M = 15.0


class ZoneMonitor:
    def __init__(self, lane: LaneGeometry, levels: LevelsCfg, image_shape):
        self.lane = lane
        self.levels = levels
        self.mask = lane.poly.mask(image_shape)
        self.area = max(1, int(np.count_nonzero(self.mask)))
        self.occupancy = 0.0          # lissée
        self.raw_occupancy = 0.0
        self.vehicles: List[Track] = []
        self.mean_speed_kmh: Optional[float] = None
        self.queue_vehicles = 0
        self.queue_length_m: Optional[float] = None
        self._buf = np.zeros_like(self.mask)
        rows = np.where(self.mask.any(axis=1))[0]
        self._rows = (int(rows.min()), int(rows.max()) + 1) if len(rows) else (0, 1)
        self.cal = None
        self._axis = None          # (min, max) de la voie le long du sens de circulation (m)

    def set_calibration(self, cal) -> None:
        self.cal = cal
        self._axis = None
        if cal is not None and self.lane.flow_ground is not None:
            proj = cal.to_ground(self.lane.poly.pts) @ self.lane.flow_ground
            self._axis = (float(proj.min()), float(proj.max()))

    def _ground_occupancy(self, inside: List[Track]) -> float:
        """Occupation longitudinale : part de la longueur de voie couverte par des véhicules
        (équivalent spatial du taux d'occupation d'une boucle magnétique)."""
        lo, hi = self._axis
        f = self.lane.flow_ground
        intervals = []
        for tr in inside:
            x1, y1, x2, y2 = tr.last.box
            g = self.cal.to_ground([((x1 + x2) / 2, y2), ((x1 + x2) / 2, y1)])
            s = float(g[0] @ f)
            away = 1.0 if float((g[1] - g[0]) @ f) >= 0 else -1.0   # le véhicule s'étend loin de la caméra
            L = CLASS_LENGTH_M.get(tr.cls, 4.5)
            a, b = sorted((s, s + away * L))
            intervals.append((max(a, lo), min(b, hi)))
        covered, end = 0.0, -1e18
        for a, b in sorted(intervals):
            if b <= a:
                continue
            if a > end:
                covered += b - a
                end = b
            elif b > end:
                covered += b - end
                end = b
        return covered / max(hi - lo, 1e-6)

    def update(self, tracks: List[Track]) -> None:
        inside = [tr for tr in tracks if self.lane.poly.contains(tr.last.img)]
        self.vehicles = inside
        if self._axis is not None and all(tr.last.ground is not None for tr in inside):
            self.raw_occupancy = self._ground_occupancy(inside)
        else:
            # sans calibration : part des lignes de l'image de la voie couvertes par l'emprise basse
            self._buf[:] = 0
            for tr in inside:
                x1, y1, x2, y2 = tr.last.box
                yb = y2 - 0.45 * (y2 - y1)
                cv2.rectangle(self._buf, (int(x1), int(yb)), (int(x2), int(y2)), 255, -1)
            covered = cv2.bitwise_and(self._buf, self.mask).any(axis=1)
            r0, r1 = self._rows
            self.raw_occupancy = float(covered[r0:r1].mean())
        a = self.levels.smoothing
        self.occupancy = (1 - a) * self.occupancy + a * self.raw_occupancy
        speeds = [tr.speed_kmh for tr in inside if tr.speed_kmh is not None]
        self.mean_speed_kmh = float(np.mean(speeds)) if speeds else None
        self._queue(inside)

    def _queue(self, inside: List[Track]) -> None:
        stopped = [tr for tr in inside if tr.is_stationary(QUEUE_SPEED_KMH, QUEUE_SPEED_PX_S)
                   and len(tr.points) > 3]
        self.queue_vehicles = len(stopped)
        self.queue_length_m = None
        if not stopped or stopped[0].last.ground is None:
            return
        if self.lane.stop_line_ground is not None:
            d = sorted(x for x in (self.lane.along(tr.last.ground) for tr in stopped) if x is not None)
            length, prev = 0.0, 0.0
            count = 0
            for x in d:
                if x < -2.0:
                    continue          # au-delà de la ligne d'arrêt
                if x - prev > QUEUE_MAX_GAP_M:
                    break
                length, prev = x, x
                count += 1
            self.queue_vehicles = count
            self.queue_length_m = round(length + (5.0 if count else 0.0), 1)
        elif self.lane.flow_ground is not None:
            proj = sorted(float(np.dot(tr.last.ground, self.lane.flow_ground)) for tr in stopped)
            self.queue_length_m = round(proj[-1] - proj[0] + 5.0, 1)

    @property
    def level(self) -> str:
        if self.occupancy >= self.levels.congested:
            return "congestionné"
        if self.occupancy >= self.levels.dense:
            return "dense"
        return "fluide"

    def snapshot(self) -> Dict:
        return {
            "vehicles": len(self.vehicles),
            "occupancy": round(self.occupancy, 3),
            "queue_vehicles": self.queue_vehicles,
            "queue_length_m": self.queue_length_m,
            "mean_speed_kmh": None if self.mean_speed_kmh is None else round(self.mean_speed_kmh, 1),
            "level": self.level,
        }
