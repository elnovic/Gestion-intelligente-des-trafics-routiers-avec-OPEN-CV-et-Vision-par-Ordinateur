"""Suivi multi-objets léger (type SORT) sans dépendance externe.

Prédiction à vitesse constante + association par IoU, puis repli sur la
distance des centres pour les petits objets rapides (faible IoU entre deux
images, fréquent sur les flux HLS à 10-15 fps).
"""
from __future__ import annotations

import numpy as np

from .types import Detection, Track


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
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _greedy(score: np.ndarray, thr: float, higher_is_better: bool = True):
    pairs, used_r, used_c = [], set(), set()
    if score.size == 0:
        return pairs
    order = np.argsort(-score if higher_is_better else score, axis=None)
    for flat in order:
        r, c = np.unravel_index(flat, score.shape)
        s = score[r, c]
        if (higher_is_better and s < thr) or (not higher_is_better and s > thr):
            break
        if r in used_r or c in used_c:
            continue
        pairs.append((r, c)); used_r.add(r); used_c.add(c)
    return pairs


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.2, max_center_dist: float = 1.0,
                 max_misses: int = 15, min_hits: int = 3, smoothing: float = 0.6):
        """
        max_center_dist : distance max des centres, en multiples de la diagonale de la boîte.
        min_hits        : nb de détections avant qu'une piste soit « confirmée ».
        """
        self.iou_thr = iou_threshold
        self.max_cd = max_center_dist
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.alpha = smoothing
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, dets: list[Detection], t: float) -> list[Track]:
        # 1) prédiction
        for tr in self.tracks:
            tr.bbox = tr.bbox + tr.velocity
        pred = np.array([tr.bbox for tr in self.tracks]) if self.tracks else np.zeros((0, 4))
        boxes = np.array([d.bbox for d in dets]) if dets else np.zeros((0, 4))

        # 2) association IoU
        pairs = _greedy(iou_matrix(pred, boxes), self.iou_thr)
        mt = {r for r, _ in pairs}; md = {c for _, c in pairs}

        # 3) repli : distance des centres pour ce qui reste
        rt = [i for i in range(len(self.tracks)) if i not in mt]
        rd = [j for j in range(len(dets)) if j not in md]
        if rt and rd:
            pc = (pred[rt, :2] + pred[rt, 2:]) / 2
            dc = (boxes[rd, :2] + boxes[rd, 2:]) / 2
            diag = np.hypot(pred[rt, 2] - pred[rt, 0], pred[rt, 3] - pred[rt, 1])
            dist = np.linalg.norm(pc[:, None] - dc[None], axis=2) / (diag[:, None] + 1e-9)
            for r, c in _greedy(dist, self.max_cd, higher_is_better=False):
                pairs.append((rt[r], rd[c]))

        matched_t = set()
        for ti, di in pairs:
            tr, d = self.tracks[ti], dets[di]
            prev = tr.bbox - tr.velocity                      # position avant prédiction
            new_v = d.bbox - prev
            tr.velocity = self.alpha * new_v + (1 - self.alpha) * tr.velocity
            tr.bbox = d.bbox.copy()
            tr.cls, tr.conf = d.cls, d.conf
            tr.hits += 1; tr.misses = 0
            tr.history.append((t, *tr.center, *tr.anchor))
            matched_t.add(ti)

        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.misses += 1
                tr.velocity *= 0.9                            # amortissement si perdu

        # 4) nouvelles pistes
        used_d = {di for _, di in pairs}
        for j, d in enumerate(dets):
            if j not in used_d:
                tr = Track(id=self._next_id, bbox=d.bbox.copy(), cls=d.cls, conf=d.conf)
                tr.history.append((t, *tr.center, *tr.anchor))
                self.tracks.append(tr)
                self._next_id += 1

        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]
        return self.confirmed()

    def confirmed(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.hits >= self.min_hits and tr.misses == 0]
