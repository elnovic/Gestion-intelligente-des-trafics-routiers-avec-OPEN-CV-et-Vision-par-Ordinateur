"""Comptage par ligne virtuelle, par sens et par catégorie (BF4) ; débit horaire."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from ..config import LineCfg
from ..geometry.shapes import side_of_line


def _within_segment(a, b, p, margin: float = 0.05) -> bool:
    """Le point se projette-t-il entre les extrémités de la ligne (avec une petite marge) ?"""
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    u = ((p[0] - ax) * vx + (p[1] - ay) * vy) / max(vx * vx + vy * vy, 1e-9)
    return -margin <= u <= 1 + margin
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
    def __init__(self, cfg: LineCfg, flow_window_s: float = 300.0, confirm: int = 2):
        self.confirm = confirm
        self.cfg = cfg
        self.id = cfg.id
        self.a, self.b = cfg.points
        self.totals: Dict[int, Dict[str, int]] = {1: defaultdict(int), -1: defaultdict(int)}
        self.recent: Deque[float] = deque()
        self.flow_window_s = flow_window_s
        self.crossings: List[Crossing] = []

    def update(self, tracks: List[Track]) -> List[Crossing]:
        """Passage compté quand la piste est restée ``confirm`` points de l'autre côté de la ligne.

        Le sens va du côté de départ au côté d'arrivée : un saut isolé du bas de la boîte
        (occultation, deux véhicules fusionnés puis séparés) ne compte ni ne retourne le sens.
        """
        new: List[Crossing] = []
        for tr in tracks:
            if self.id in tr.crossed:
                continue
            st = tr.rule_state.setdefault(f"lc_{self.id}", {"side": None, "run": 0, "cand": None, "spanned": False})
            p = tr.last.img
            side = 1 if side_of_line(self.a, self.b, p) >= 0 else -1
            if not _within_segment(self.a, self.b, p):
                continue
            if st["side"] is None:
                st["side"] = side
                continue
            if side == st["side"]:
                st["run"], st["cand"] = 0, None
                continue
            st["run"] += 1
            if st["cand"] is None:
                st["cand"] = (tr.last_t, tr.speed_kmh)
            if st["run"] < self.confirm:
                continue
            d = side                         # +1 : arrivée du côté « + » (cf. crossing_direction)
            tr.crossed.add(self.id)
            t0, v0 = st["cand"]
            c = Crossing(self.id, t0, tr.id, d, tr.cls, v0 if v0 is not None else tr.speed_kmh)
            self.totals[d][tr.cls] += 1
            self.recent.append(c.t)
            self.crossings.append(c)
            new.append(c)
        return new

    def finalize(self, tracks: List[Track]) -> List[Crossing]:
        """Fin de flux : compte les pistes passées de l'autre côté mais pas encore confirmées."""
        new: List[Crossing] = []
        for tr in tracks:
            st = tr.rule_state.get(f"lc_{self.id}")
            if self.id in tr.crossed or not st or not st.get("run"):
                continue
            tr.crossed.add(self.id)
            d = -st["side"]
            t0, v0 = st["cand"]
            c = Crossing(self.id, t0, tr.id, d, tr.cls, v0)
            self.totals[d][tr.cls] += 1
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
