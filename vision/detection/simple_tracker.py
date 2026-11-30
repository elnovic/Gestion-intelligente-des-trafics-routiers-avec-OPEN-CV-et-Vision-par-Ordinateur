"""Suivi multi-objets léger pour le backend OpenCV, inspiré de ByteTrack.

Association en deux passes (détections de forte puis de faible confiance) par IoU et
algorithme hongrois, prédiction à vitesse constante, confirmation après ``min_hits``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..types import Detection


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


@dataclass
class _T:
    id: int
    box: np.ndarray
    cls: str
    conf: float
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    age: int = 0          # images depuis la dernière association
    confirmed: bool = False

    def predict(self) -> np.ndarray:
        return self.box + self.vel


class SimpleTracker:
    def __init__(self, iou_thr: float = 0.2, high_conf: float = 0.5, min_hits: int = 2,
                 max_age: int = 15):
        self.iou_thr, self.high_conf = iou_thr, high_conf
        self.min_hits, self.max_age = min_hits, max_age
        self.tracks: List[_T] = []
        self._next = 1

    def reset(self) -> None:
        self.tracks.clear()

    def _match(self, tracks: List[_T], dets: List[Detection]):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        pred = np.array([t.predict() for t in tracks])
        boxes = np.array([d.box for d in dets], dtype=np.float64)
        iou = iou_matrix(pred, boxes)
        r, c = linear_sum_assignment(-iou)
        matches, ut, ud = [], set(range(len(tracks))), set(range(len(dets)))
        for i, j in zip(r, c):
            if iou[i, j] >= self.iou_thr:
                matches.append((i, j))
                ut.discard(i)
                ud.discard(j)
        return matches, sorted(ut), sorted(ud)

    def _match_distance(self, tracks: List[_T], dets: List[Detection], max_norm: float = 1.2):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        pred = np.array([t.predict() for t in tracks])
        boxes = np.array([d.box for d in dets], dtype=np.float64)
        pc = (pred[:, :2] + pred[:, 2:]) / 2
        dc = (boxes[:, :2] + boxes[:, 2:]) / 2
        diag = np.maximum(np.hypot(*(pred[:, 2:] - pred[:, :2]).T)[:, None],
                          np.hypot(*(boxes[:, 2:] - boxes[:, :2]).T)[None, :])
        cost = np.linalg.norm(pc[:, None, :] - dc[None, :, :], axis=2) / np.maximum(diag, 1e-6)
        r, c = linear_sum_assignment(cost)
        matches, ut, ud = [], set(range(len(tracks))), set(range(len(dets)))
        for i, j in zip(r, c):
            if cost[i, j] <= max_norm:
                matches.append((i, j))
                ut.discard(i)
                ud.discard(j)
        return matches, sorted(ut), sorted(ud)

    def update(self, dets: List[Detection]) -> List[Detection]:
        high = [d for d in dets if d.conf >= self.high_conf]
        low = [d for d in dets if d.conf < self.high_conf]
        out: List[Detection] = []

        def _apply(t: _T, d: Detection):
            nb = np.asarray(d.box, dtype=np.float64)
            t.vel = 0.6 * t.vel + 0.4 * (nb - t.box)
            t.box, t.conf, t.age = nb, d.conf, 0
            t.hits += 1
            t.cls = d.cls
            if t.hits >= self.min_hits:
                t.confirmed = True
            if t.confirmed:
                out.append(Detection(tuple(nb), d.cls, d.conf, t.id))

        m1, ut, ud = self._match(self.tracks, high)
        for i, j in m1:
            _apply(self.tracks[i], high[j])
        rest = [self.tracks[i] for i in ut]
        m2, ut2, _ = self._match(rest, low)
        for i, j in m2:
            _apply(rest[i], low[j])
        # 3e passe : distance des centres (déplacements plus grands que la boîte à faible cadence)
        rest2 = [rest[i] for i in ut2]
        ud_dets = [high[j] for j in ud]
        m3, ut3, ud3 = self._match_distance(rest2, ud_dets)
        for i, j in m3:
            _apply(rest2[i], ud_dets[j])
        ut2 = [ut2[i] for i in ut3]
        ud = [ud[j] for j in ud3]
        for i in ut2:
            t = rest[i]
            t.age += 1
            t.box = t.predict()
            t.vel *= 0.8
        for j in ud:
            d = high[j]
            self.tracks.append(_T(self._next, np.asarray(d.box, dtype=np.float64), d.cls, d.conf,
                                  confirmed=self.min_hits <= 1))
            if self.min_hits <= 1:
                out.append(Detection(d.box, d.cls, d.conf, self._next))
            self._next += 1
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        return out
