"""Détection d'une caméra déplacée (caméras orientables des DOT) par points d'intérêt ORB.

On garde une image de référence (celle de la calibration). Périodiquement, on apparie les
points ORB de l'image courante avec la référence et on estime le déplacement global
(homographie RANSAC). Un déplacement important ou une perte d'appariement, confirmés sur
plusieurs vérifications, signifient que la caméra a bougé : la calibration n'est plus valable.
"""
from __future__ import annotations

import cv2
import numpy as np


class SceneMonitor:
    def __init__(self, check_every_s: float = 5.0, max_shift_px: float = 12.0,
                 min_inlier_ratio: float = 0.35, confirm: int = 2, width: int = 480):
        self.every, self.max_shift, self.min_ratio = check_every_s, max_shift_px, min_inlier_ratio
        self.confirm, self.width = confirm, width
        self.orb = cv2.ORB_create(1000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref = None
        self._last_check = -1e9
        self._bad = 0
        self.moved = False
        self.last_shift = 0.0
        self.last_ratio = 1.0

    def _features(self, image):
        s = self.width / image.shape[1]
        g = cv2.cvtColor(cv2.resize(image, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(g, None)
        return kp, des, g.shape, s

    def set_reference(self, image) -> None:
        self.ref = self._features(image)
        self._bad, self.moved = 0, False

    def update(self, image, t: float) -> bool | None:
        """Renvoie True au moment où le déplacement est confirmé, None sinon."""
        if self.ref is None:
            self.set_reference(image)
            return None
        if t - self._last_check < self.every:
            return None
        self._last_check = t
        kp_r, des_r, shape, s = self.ref
        kp, des, _, _ = self._features(image)
        bad = True
        if des is not None and des_r is not None and len(kp) >= 20:
            m = self.matcher.match(des_r, des)
            if len(m) >= 15:
                src = np.float32([kp_r[x.queryIdx].pt for x in m])
                dst = np.float32([kp[x.trainIdx].pt for x in m])
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                if H is not None:
                    h, w = shape
                    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
                    shift = np.linalg.norm(cv2.perspectiveTransform(corners, H) - corners, axis=2).mean()
                    self.last_shift = float(shift / s)          # en pixels de l'image d'analyse
                    self.last_ratio = float(inl.sum()) / len(m)
                    bad = self.last_shift > self.max_shift or self.last_ratio < self.min_ratio
        self._bad = self._bad + 1 if bad else 0
        if self._bad >= self.confirm and not self.moved:
            self.moved = True
            return True
        if self._bad == 0:
            self.moved = False
        return None
