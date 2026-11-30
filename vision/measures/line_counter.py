"""Comptage par ligne virtuelle, par sens et par catégorie (BF4) ; débit horaire."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from ..config import LineCfg
from ..geometry.shapes import crossing_direction
from ..tracking.track_store import Track


@dataclass
class Crossing:
    line_id: str
    t: float
    track_id: int
    direction: int          # +1 / -1
    cls: str
    speed_kmh: Optional[float]


class LineCounter:
    def __init__(self, cfg: LineCfg, flow_window_s: float = 300.0):
        self.cfg = cfg
        self.id = cfg.id
        self.a, self.b = cfg.points
        self.totals: Dict[int, Dict[str, int]] = {1: defaultdict(int), -1: defaultdict(int)}
        self.recent: Deque[float] = deque()
        self.flow_window_s = flow_window_s
        self.crossings: List[Crossing] = []

    def update(self, tracks: List[Track]) -> List[Crossing]:
        new: List[Crossing] = []
        for tr in tracks:
            if self.id in tr.crossed or tr.prev is None:
                continue
            d = crossing_direction(self.a, self.b, tr.prev.img, tr.last.img)
            if d is None:
                continue
            tr.crossed.add(self.id)
            c = Crossing(self.id, tr.last_t, tr.id, d, tr.cls, tr.speed_kmh)
            self.totals[d][tr.cls] += 1
            self.recent.append(c.t)
            self.crossings.append(c)
            new.append(c)
        return new

    def snapshot(self, t: float) -> dict:
        while self.recent and t - self.recent[0] > self.flow_window_s:
            self.recent.popleft()
        span = min(self.flow_window_s, max(t, 1.0))
        pos, neg = dict(self.totals[1]), dict(self.totals[-1])
        return {
            "totals": {self.cfg.positive_label: pos, self.cfg.negative_label: neg},
            "total": sum(pos.values()) + sum(neg.values()),
            "flow_veh_h": round(len(self.recent) * 3600.0 / span, 1),
        }
