"""Détection d'un déplacement de la caméra (caméras 511 orientables).

Points d'intérêt ORB sur les zones statiques (hors voies) comparés à une image de
référence ; transformation estimée par RANSAC. Un décalage moyen > 12 px confirmé
deux fois déclenche l'incident « caméra déplacée » et suspend les règles jusqu'à la
recalibration.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from ..config import CameraMovedRule


class SceneMonitor:
    def __init__(self, cfg: CameraMovedRule, static_mask: Optional[np.ndarray] = None,
                 n_features: int = 1500):
        self.cfg = cfg
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.static_mask = static_mask
        self.ref_kp = self.ref_des = None
        self.ref_shape = None
        self.strikes = 0
        self.moved = False
        self.last_check = -1e9
        self.last_shift = 0.0

    def set_reference(self, image: np.ndarray) -> None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = self.static_mask if self.static_mask is not None and \
            self.static_mask.shape == gray.shape else None
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(gray, mask)
        self.ref_shape = gray.shape
        self.strikes, self.moved = 0, False

    def has_reference(self) -> bool:
        return self.ref_des is not None and len(self.ref_kp) >= 20

    def measure_shift(self, image: np.ndarray) -> Optional[float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(kp) < 20 or not self.has_reference():
            return None
        matches = self.matcher.match(self.ref_des, des)
        if len(matches) < 15:
            return float("inf")          # scène méconnaissable
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or inl is None or inl.sum() < 10:
            return float("inf")
        h, w = self.ref_shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        moved = corners @ M[:, :2].T + M[:, 2]
        return float(np.linalg.norm(moved - corners, axis=1).mean())

    def check(self, image: np.ndarray, t: float) -> bool:
        """Renvoie True au moment où le déplacement est confirmé (une seule fois)."""
        if self.moved or t - self.last_check < self.cfg.check_every_s:
            return False
        self.last_check = t
        if not self.has_reference():
            self.set_reference(image)
            return False
        shift = self.measure_shift(image)
        if shift is None:
            return False
        self.last_shift = shift
        if shift > self.cfg.max_shift_px:
            self.strikes += 1
            if self.strikes >= self.cfg.confirmations:
                self.moved = True
                return True
        else:
            self.strikes = 0
        return False


def static_mask_from_lanes(shape, lane_masks: List[np.ndarray]) -> Optional[np.ndarray]:
    mask = np.full(shape[:2], 255, np.uint8)
    for m in lane_masks:
        mask[m > 0] = 0
    return mask if np.count_nonzero(mask) > 0.15 * mask.size else None
