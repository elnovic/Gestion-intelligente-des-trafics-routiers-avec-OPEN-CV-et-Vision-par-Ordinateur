"""Backend de détection « sans modèle » (décision D8).

Soustraction de fond sélective : le fond n'est mis à jour que là où rien n'est détecté,
si bien qu'un véhicule arrêté n'est pas absorbé dans le fond (indispensable pour les
règles « arrêt interdit » et « véhicule arrêté »). La catégorie est estimée à partir de
l'emprise au sol (largeur, longueur) lorsque la calibration est disponible.

Ce backend sert aux tests automatiques partout (aucune dépendance lourde) et de base de
comparaison pour YOLO26. Il ne détecte pas les feux tricolores : utiliser une ROI.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..config import DetectorCfg
from ..types import Detection, Frame
from .base import DetectorTracker
from .simple_tracker import SimpleTracker


class SelectiveBackground:
    def __init__(self, threshold: int = 28, alpha: float = 0.02, init_frames: int = 12):
        self.threshold, self.alpha, self.init_frames = threshold, alpha, init_frames
        self.bg: Optional[np.ndarray] = None
        self._stack: List[np.ndarray] = []

    def reset(self) -> None:
        self.bg, self._stack = None, []

    def apply(self, img: np.ndarray) -> Optional[np.ndarray]:
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        if self.bg is None:
            self._stack.append(blur)
            if len(self._stack) < self.init_frames:
                return None
            self.bg = np.median(np.stack(self._stack), axis=0).astype(np.float32)
            self._stack = []
        diff = cv2.absdiff(blur.astype(np.float32), self.bg).max(axis=2)
        fg = (diff > self.threshold).astype(np.uint8) * 255
        if fg.mean() > 0.6 * 255:          # changement global (éclairage) : réapprendre
            self.reset()
            return None
        protect = cv2.dilate(fg, np.ones((15, 15), np.uint8)) > 0
        upd = ~protect
        self.bg[upd] = (1 - self.alpha) * self.bg[upd] + self.alpha * blur.astype(np.float32)[upd]
        return fg


class OpenCVDetector(DetectorTracker):
    name = "opencv"

    def __init__(self, cfg: DetectorCfg):
        super().__init__(cfg)
        self.bg = SelectiveBackground(threshold=cfg.bg_threshold)
        self.tracker = SimpleTracker(iou_thr=0.15, min_hits=2, max_age=12)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.last_mask: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.bg.reset()
        self.tracker.reset()

    def reset_tracks(self) -> None:
        self.tracker.reset()

    def _classify(self, contour: np.ndarray, box) -> Tuple[str, float]:
        if self.calibration is None:
            w, h = box[2] - box[0], box[3] - box[1]
            return ("truck" if w * h > 9000 else "motorcycle" if w < 18 else "car"), 0.6
        g = self.calibration.to_ground(contour.reshape(-1, 2).astype(np.float64))
        (_, _), (a, b), _ = cv2.minAreaRect(g.astype(np.float32))
        width, length = sorted((a, b))
        if length > 9.5:
            return "bus", 0.6
        if length > 6.0 or width > 2.4:
            return "truck", 0.6
        if width < 1.2 and length < 3.0:
            return "motorcycle", 0.6
        return "car", 0.7

    def update(self, frame: Frame):
        fg = self.bg.apply(frame.image)
        if fg is None:
            return [], []
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        self.last_mask = fg
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.cfg.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(c)
            box = (float(x), float(y), float(x + w), float(y + h))
            cls, conf = self._classify(c, box)
            fill = area / max(1.0, w * h)
            dets.append(Detection(box, cls, min(0.95, conf * (0.6 + 0.6 * fill))))
        return self.tracker.update(dets), []
