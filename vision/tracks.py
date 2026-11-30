"""Mémoire des véhicules suivis : trajectoire image + sol, vitesse robuste, classe stable."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .detection import Detection
from .geometry import GroundCalibration


@dataclass
class Track:
    id: int
    bbox: np.ndarray
    first_t: float
    last_t: float
    votes: Counter = field(default_factory=Counter)
    # historique : (t, x_image, y_image, x_sol, y_sol) — sol = NaN sans calibration
    hist: deque = field(default_factory=lambda: deque(maxlen=150))
    speed_kmh: float | None = None
    _speeds: deque = field(default_factory=lambda: deque(maxlen=5))

    @property
    def cls(self) -> str:
        return self.votes.most_common(1)[0][0] if self.votes else "vehicle"

    @property
    def point(self) -> tuple[float, float]:
        return self.hist[-1][1], self.hist[-1][2]

    @property
    def prev_point(self) -> tuple[float, float] | None:
        return (self.hist[-2][1], self.hist[-2][2]) if len(self.hist) >= 2 else None

    @property
    def ground(self) -> np.ndarray | None:
        g = np.array(self.hist[-1][3:5])
        return None if np.isnan(g).any() else g

    def ground_velocity(self, window_s: float = 1.5) -> np.ndarray | None:
        """Vitesse au sol (m/s, vecteur) par régression linéaire sur la fenêtre."""
        h = [e for e in self.hist if self.last_t - e[0] <= window_s]
        if len(h) < 3 or np.isnan(h[-1][3]):
            return None
        a = np.array(h)
        t = a[:, 0] - a[0, 0]
        if t[-1] < 0.4:
            return None
        A = np.vstack([t, np.ones_like(t)]).T
        coef, *_ = np.linalg.lstsq(A, a[:, 3:5], rcond=None)
        return coef[0]

    def image_velocity(self, window_s: float = 1.5) -> np.ndarray | None:
        h = [e for e in self.hist if self.last_t - e[0] <= window_s]
        if len(h) < 2 or h[-1][0] - h[0][0] < 0.3:
            return None
        return (np.array(h[-1][1:3]) - np.array(h[0][1:3])) / (h[-1][0] - h[0][0])

    def displacement_m(self, window_s: float) -> float:
        h = [e for e in self.hist if self.last_t - e[0] <= window_s]
        if len(h) < 2 or np.isnan(h[-1][3]):
            return 0.0
        return float(np.hypot(h[-1][3] - h[0][3], h[-1][4] - h[0][4]))


class TrackStore:
    def __init__(self, calib: GroundCalibration | None, anchor: str = "bottom", ttl_s: float = 3.0):
        self.calib, self.anchor, self.ttl = calib, anchor, ttl_s
        self.tracks: dict[int, Track] = {}

    def _anchor(self, b: np.ndarray) -> tuple[float, float]:
        cx = (b[0] + b[2]) / 2
        return (cx, (b[1] + b[3]) / 2) if self.anchor == "center" else (cx, b[3])

    def update(self, dets: list[Detection], t: float) -> list[Track]:
        """Met à jour les pistes à partir des détections suivies (avec track_id)."""
        active = []
        vdets = [d for d in dets if d.track_id is not None and d.cls != "traffic_light"]
        if self.calib is not None and vdets:
            ground = self.calib.to_ground([self._anchor(d.bbox) for d in vdets])
        else:
            ground = np.full((len(vdets), 2), np.nan)
        for d, g in zip(vdets, ground):
            tr = self.tracks.get(d.track_id)
            if tr is None:
                tr = self.tracks[d.track_id] = Track(d.track_id, d.bbox, t, t)
            tr.bbox, tr.last_t = d.bbox, t
            tr.votes[d.cls] += d.conf
            tr.hist.append((t, *self._anchor(d.bbox), float(g[0]), float(g[1])))
            v = tr.ground_velocity()
            if v is not None:
                tr._speeds.append(float(np.linalg.norm(v)) * 3.6)
                tr.speed_kmh = float(np.median(tr._speeds))
            active.append(tr)
        for tid in [i for i, tr in self.tracks.items() if t - tr.last_t > self.ttl]:
            del self.tracks[tid]
        return active
