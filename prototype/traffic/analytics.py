"""Mesures de trafic : comptage par ligne, densité par voie, vitesse."""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from .types import Track


def _pt(entry, anchor: str) -> tuple[float, float]:
    # entrée d'historique : (t, cx, cy, ax, ay)
    return (entry[1], entry[2]) if anchor == "center" else (entry[3], entry[4])


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p1, p2, q1, q2) -> bool:
    """Le déplacement p1->p2 franchit-il le segment q1-q2 ?

    Demi-plans semi-ouverts (un point exactement sur la ligne compte du côté
    « positif ») : un véhicule qui s'arrête pile sur la ligne n'est ni perdu ni
    compté deux fois.
    """
    s1 = _cross(q1, q2, p1) >= 0
    s2 = _cross(q1, q2, p2) >= 0
    if s1 == s2:
        return False
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    return d3 * d4 <= 0


# --------------------------------------------------------------------- vitesse

class SpeedEstimator:
    """Vitesse (km/h) à partir du déplacement du point d'ancrage.

    Deux calibrations possibles :
    - `px_per_meter` : échelle constante (vue zénithale ou quasi-orthogonale) ;
    - `homography`   : 4 points image -> 4 points sol en mètres (caméra en perspective),
      p. ex. les coins d'un passage piéton ou la longueur connue des marquages.
    """

    def __init__(self, px_per_meter: float | None = None,
                 image_points=None, world_points=None,
                 window_s: float = 1.0, anchor: str = "bottom"):
        self.H = None
        if image_points is not None and world_points is not None:
            self.H, _ = cv2.findHomography(np.float32(image_points), np.float32(world_points))
        self.ppm = px_per_meter
        if self.H is None and not self.ppm:
            raise ValueError("Calibration requise : px_per_meter ou homographie")
        self.window = window_s
        self.anchor = anchor

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        if self.H is not None:
            return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32),
                                            self.H).reshape(-1, 2)
        return pts / self.ppm

    def update(self, tracks: list[Track]) -> None:
        for tr in tracks:
            h = list(tr.history)
            if len(h) < 3:
                continue
            t_now = h[-1][0]
            old = next((e for e in h if t_now - e[0] <= self.window), h[0])
            dt = t_now - old[0]
            if dt <= 0.2:
                continue
            w = self.to_world(np.array([_pt(old, self.anchor), _pt(h[-1], self.anchor)]))
            v = float(np.linalg.norm(w[1] - w[0]) / dt * 3.6)
            tr.speed_kmh = v if tr.speed_kmh is None else 0.7 * tr.speed_kmh + 0.3 * v


# --------------------------------------------------------------------- comptage

class CountingLine:
    """Compte les véhicules qui franchissent un segment, par sens et par classe."""

    def __init__(self, name: str, p1, p2, anchor: str = "bottom"):
        self.name = name
        self.p1, self.p2 = tuple(map(float, p1)), tuple(map(float, p2))
        self.anchor = anchor
        self.counted: set[int] = set()
        self.by_dir = Counter()
        self.by_class = Counter()
        self.events: list[tuple] = []   # (t, id, sens, classe, vitesse_kmh)

    @property
    def total(self) -> int:
        return sum(self.by_dir.values())

    def update(self, tracks: list[Track]) -> list[int]:
        crossed = []
        for tr in tracks:
            if tr.id in self.counted or len(tr.history) < 2:
                continue
            a, b = _pt(tr.history[-2], self.anchor), _pt(tr.history[-1], self.anchor)
            if segments_intersect(a, b, self.p1, self.p2):
                # sens : côté de la ligne où se trouve le véhicule après franchissement
                d = "positive" if _cross(self.p1, self.p2, b) > 0 else "negative"
                self.counted.add(tr.id)
                self.by_dir[d] += 1
                self.by_class[tr.cls] += 1
                self.events.append((tr.history[-1][0], tr.id, d, tr.cls, tr.speed_kmh))
                crossed.append(tr.id)
        return crossed


# --------------------------------------------------------------------- zones / voies

class LaneZone:
    """Zone d'approche d'une voie : nombre de véhicules, occupation, file d'attente."""

    def __init__(self, name: str, polygon, anchor: str = "bottom",
                 thresholds=(0.15, 0.35), stopped_kmh: float = 5.0, ema: float = 0.2):
        self.name = name
        self.poly = np.array(polygon, np.int32)
        self.anchor = anchor
        self.th_low, self.th_high = thresholds
        self.stopped_kmh = stopped_kmh
        self.ema = ema
        self.area = float(cv2.contourArea(self.poly))
        self._mask = None
        self.count = 0
        self.queue = 0
        self.occupancy = 0.0
        self.occupancy_smooth = 0.0
        self.count_smooth = 0.0
        self.mean_speed: float | None = None
        self.by_class = Counter()

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.poly, (float(x), float(y)), False) >= 0

    def update(self, tracks: list[Track], frame_shape) -> None:
        h, w = frame_shape[:2]
        if self._mask is None or self._mask.shape != (h, w):
            self._mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self._mask, [self.poly], 1)
        inside = [tr for tr in tracks if self.contains(*tr.point(self.anchor))]
        boxes = np.zeros((h, w), np.uint8)
        for tr in inside:
            x1, y1, x2, y2 = np.clip(tr.bbox, 0, [w - 1, h - 1, w - 1, h - 1]).astype(int)
            boxes[y1:y2, x1:x2] = 1
        self.occupancy = float((boxes & self._mask).sum()) / max(self.area, 1.0)
        self.count = len(inside)
        speeds = [tr.speed_kmh for tr in inside if tr.speed_kmh is not None]
        self.mean_speed = float(np.mean(speeds)) if speeds else None
        self.queue = sum(1 for s in speeds if s < self.stopped_kmh)
        self.by_class = Counter(tr.cls for tr in inside)
        a = self.ema
        self.occupancy_smooth = a * self.occupancy + (1 - a) * self.occupancy_smooth
        self.count_smooth = a * self.count + (1 - a) * self.count_smooth

    @property
    def level(self) -> str:
        o = self.occupancy_smooth
        return "fluide" if o < self.th_low else ("dense" if o < self.th_high else "congestionne")

    @property
    def demand(self) -> float:
        """Pression de la voie pour le contrôleur : véhicules + bonus file d'attente."""
        return self.count_smooth + 0.5 * self.queue


def summarize(lines: list[CountingLine], zones: list[LaneZone]) -> dict:
    out = defaultdict(dict)
    for ln in lines:
        out["lines"][ln.name] = {"total": ln.total, **dict(ln.by_dir),
                                 "classes": dict(ln.by_class)}
    for z in zones:
        out["zones"][z.name] = {"count": z.count, "queue": z.queue,
                                "occupancy": round(z.occupancy_smooth, 3), "level": z.level,
                                "mean_speed_kmh": None if z.mean_speed is None
                                else round(z.mean_speed, 1)}
    return dict(out)
