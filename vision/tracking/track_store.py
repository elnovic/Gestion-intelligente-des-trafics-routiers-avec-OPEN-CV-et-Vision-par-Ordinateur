"""Mémoire des trajectoires : positions image et sol, vitesse lissée, catégorie majoritaire.

Vitesse : régression linéaire des positions au sol sur une fenêtre glissante de 1,5 s,
puis médiane des dernières estimations (garde-fou du tableau 12).
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.calibration import GroundCalibration
from ..types import Detection


@dataclass
class TrackPoint:
    t: float
    img: Tuple[float, float]
    ground: Optional[Tuple[float, float]]
    box: Tuple[float, float, float, float]


@dataclass
class Track:
    id: int
    first_t: float
    points: Deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=600))
    class_votes: Counter = field(default_factory=Counter)
    speed_estimates: Deque[float] = field(default_factory=lambda: deque(maxlen=7))
    px_speed_estimates: Deque[float] = field(default_factory=lambda: deque(maxlen=7))
    speed_kmh: Optional[float] = None       # vitesse lissée (None sans calibration)
    px_speed: float = 0.0                   # vitesse en pixels/s (toujours disponible)
    velocity_ground: Optional[np.ndarray] = None
    last_t: float = 0.0
    conf: float = 0.0
    rule_state: Dict[str, object] = field(default_factory=dict)
    fired: set = field(default_factory=set)       # (règle) déjà déclenchées : une fois par type
    crossed: set = field(default_factory=set)     # lignes déjà franchies

    rider: bool = False                     # personne reconnue comme motard (option detector.riders)

    @property
    def cls(self) -> str:
        top = self.class_votes.most_common(1)[0][0] if self.class_votes else "car"
        if top == "person":
            return "motorcycle" if self.rider else "person"
        return top

    @property
    def last(self) -> TrackPoint:
        return self.points[-1]

    @property
    def prev(self) -> Optional[TrackPoint]:
        return self.points[-2] if len(self.points) >= 2 else None

    def window(self, seconds: float) -> List[TrackPoint]:
        t_end = self.last_t
        out = []
        for p in reversed(self.points):
            if t_end - p.t > seconds:
                break
            out.append(p)
        return out[::-1]

    def is_stationary(self, max_kmh: float, max_px_s: float) -> bool:
        if self.speed_kmh is not None:
            return self.speed_kmh < max_kmh
        return self.px_speed < max_px_s


def _regress_velocity(ts: np.ndarray, xy: np.ndarray) -> np.ndarray:
    t = ts - ts.mean()
    den = float((t * t).sum())
    if den <= 0:
        return np.zeros(2)
    return (t[:, None] * (xy - xy.mean(axis=0))).sum(axis=0) / den


class TrackStore:
    def __init__(self, speed_window_s: float = 1.5, min_span_s: float = 0.5,
                 forget_after_s: float = 2.0, max_speed_ms: float = 70.0, class_vote: str = "area",
                 rider_min_speed_h: float = 1.2):
        self.speed_window_s = speed_window_s
        self.min_span_s = min_span_s
        self.forget_after_s = forget_after_s
        self.max_speed_ms = max_speed_ms       # au-delà : discontinuité (saut d'image, mauvaise association)
        self.class_vote = class_vote
        self.rider_min_speed_h = rider_min_speed_h
        self.tracks: Dict[int, Track] = {}
        self.calibration: Optional[GroundCalibration] = None
        self.finished: List[Track] = []        # pistes terminées (évaluation)

    def set_calibration(self, cal: Optional[GroundCalibration]) -> None:
        self.calibration = cal
        for tr in self.tracks.values():         # recalcul des positions au sol
            for i, p in enumerate(tr.points):
                g = tuple(cal.to_ground([p.img])[0]) if cal else None
                tr.points[i] = TrackPoint(p.t, p.img, g, p.box)
            tr.speed_estimates.clear()

    def reset(self) -> None:
        self.finished.extend(self.tracks.values())
        self.tracks.clear()

    def update(self, dets: List[Detection], t: float) -> List[Track]:
        seen: List[Track] = []
        # oubli des pistes périmées AVANT l'association (évite de prolonger une piste après une coupure)
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > self.forget_after_s]:
            self.finished.append(self.tracks.pop(tid))
        cal = self.calibration
        ground = cal.to_ground([d.bottom_center for d in dets]) if (cal and dets) else None
        for i, d in enumerate(dets):
            if d.track_id is None:
                continue
            tr = self.tracks.get(d.track_id)
            if tr is None:
                tr = self.tracks[d.track_id] = Track(d.track_id, t)
            g = tuple(map(float, ground[i])) if ground is not None else None
            if tr.points and self._is_jump(tr.last, d, g, t):
                tr.points.clear()
                tr.speed_estimates.clear()
                tr.px_speed_estimates.clear()
                tr.speed_kmh = None
                tr.rule_state.clear()
            tr.points.append(TrackPoint(t, d.bottom_center, g, d.box))
            x1, y1, x2, y2 = d.box
            area = max(x2 - x1, 1.0) * max(y2 - y1, 1.0)
            tr.class_votes[d.cls] += d.conf * area if self.class_vote == "area" else d.conf
            tr.last_t, tr.conf = t, d.conf
            self._estimate_speed(tr)
            if d.cls == "person" and len(tr.points) >= 3:
                hs = [p.box[3] - p.box[1] for p in list(tr.points)[-8:] if p.box is not None]
                h = float(np.median(hs)) if hs else 0.0
                tr.rider = h > 0 and tr.px_speed / h >= self.rider_min_speed_h
            seen.append(tr)
        return seen

    def _is_jump(self, last: TrackPoint, d: Detection, g, t: float) -> bool:
        dt = max(t - last.t, 1e-3)
        if g is not None and last.ground is not None:
            return float(np.hypot(g[0] - last.ground[0], g[1] - last.ground[1])) / dt > self.max_speed_ms
        x1, y1, x2, y2 = d.box
        diag = float(np.hypot(x2 - x1, y2 - y1))
        moved = float(np.hypot(d.bottom_center[0] - last.img[0], d.bottom_center[1] - last.img[1]))
        return moved > 3.0 * diag and dt < 0.5

    def _estimate_speed(self, tr: Track) -> None:
        win = tr.window(self.speed_window_s)
        if len(win) < 3 or win[-1].t - win[0].t < self.min_span_s:
            return
        ts = np.array([p.t for p in win])
        img = np.array([p.img for p in win])
        tr.px_speed_estimates.append(float(np.linalg.norm(_regress_velocity(ts, img))))
        tr.px_speed = float(np.median(tr.px_speed_estimates))
        if win[-1].ground is not None and all(p.ground is not None for p in win):
            v = _regress_velocity(ts, np.array([p.ground for p in win]))
            tr.velocity_ground = v
            tr.speed_estimates.append(float(np.linalg.norm(v)) * 3.6)
            tr.speed_kmh = float(np.median(tr.speed_estimates))
        else:
            tr.speed_kmh = None

    def active(self) -> List[Track]:
        return list(self.tracks.values())
