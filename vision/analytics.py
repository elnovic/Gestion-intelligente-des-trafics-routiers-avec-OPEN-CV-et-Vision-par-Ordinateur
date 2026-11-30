"""Mesures de trafic : comptage par ligne, état des voies (occupation, file, vitesse, niveau)."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .config import LineConfig, ZoneConfig
from .geometry import Polygon, crosses, side
from .tracks import Track


class LineCounter:
    def __init__(self, cfg: LineConfig):
        self.cfg = cfg
        self.name, self.p1, self.p2 = cfg.name, tuple(cfg.p1), tuple(cfg.p2)
        self.counted: set[int] = set()
        self.by_dir: Counter = Counter()
        self.by_class: Counter = Counter()
        self._window: list[float] = []            # instants de passage (débit)

    @property
    def total(self) -> int:
        return sum(self.by_dir.values())

    def update(self, tracks: list[Track]) -> list[tuple[Track, str]]:
        """Renvoie les (piste, sens) qui viennent de franchir la ligne."""
        crossed = []
        for tr in tracks:
            if tr.id in self.counted or tr.prev_point is None:
                continue
            if crosses(tr.prev_point, tr.point, self.p1, self.p2):
                d = "positif" if side(self.p1, self.p2, tr.point) else "negatif"
                self.counted.add(tr.id)
                self.by_dir[d] += 1
                self.by_class[tr.cls] += 1
                self._window.append(tr.last_t)
                crossed.append((tr, d))
        return crossed

    def flow_veh_h(self, t: float, window_s: float = 300.0) -> float:
        self._window = [x for x in self._window if t - x <= window_s]
        span = min(window_s, max(t, 1.0))
        return len(self._window) * 3600.0 / span


class ZoneMonitor:
    def __init__(self, cfg: ZoneConfig, stopped_kmh: float = 3.0, ema: float = 0.2):
        self.cfg, self.name = cfg, cfg.name
        self.poly = Polygon(cfg.polygon)
        self.stopped_kmh, self.ema = stopped_kmh, ema
        self._mask: np.ndarray | None = None
        self.inside: list[Track] = []
        self.count = 0
        self.queue = 0
        self.occupancy = 0.0
        self.mean_speed: float | None = None
        self.by_class: Counter = Counter()

    def update(self, tracks: list[Track], shape) -> None:
        h, w = shape[:2]
        if self._mask is None or self._mask.shape != (h, w):
            self._mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self._mask, [self.poly.pts.astype(np.int32)], 1)
        self.inside = [tr for tr in tracks if self.poly.contains(*tr.point)]
        occ = np.zeros((h, w), np.uint8)
        for tr in self.inside:
            x1, y1, x2, y2 = np.clip(tr.bbox, 0, [w - 1, h - 1, w - 1, h - 1]).astype(int)
            occ[y1:y2, x1:x2] = 1
        raw = float((occ & self._mask).sum()) / max(self.poly.area, 1.0)
        self.occupancy = self.ema * raw + (1 - self.ema) * self.occupancy
        self.count = len(self.inside)
        speeds = [tr.speed_kmh for tr in self.inside if tr.speed_kmh is not None]
        self.mean_speed = float(np.mean(speeds)) if speeds else None
        self.queue = sum(s < self.stopped_kmh for s in speeds)
        self.by_class = Counter(tr.cls for tr in self.inside)

    @property
    def level(self) -> str:
        lo, hi = self.cfg.level_thresholds
        return "fluide" if self.occupancy < lo else "dense" if self.occupancy < hi else "congestionne"

    def snapshot(self) -> dict:
        return {"count": self.count, "queue": self.queue, "occupancy": round(self.occupancy, 3),
                "mean_speed_kmh": None if self.mean_speed is None else round(self.mean_speed, 1),
                "level": self.level, "classes": dict(self.by_class)}
