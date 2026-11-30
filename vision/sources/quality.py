"""Contrôle de qualité des images (BNF5) : image noire, saturée, figée ou floue.

Une image inutilisable suspend les mesures, qui sont publiées avec ``valid = False``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from ..config import DegradedRule


@dataclass
class QualityReport:
    usable: bool
    reasons: List[str] = field(default_factory=list)
    brightness: float = 0.0
    sharpness: float = 0.0
    frozen_for_s: float = 0.0
    degraded_event: Optional[str] = None   # raison à publier comme incident « source dégradée »


class QualityChecker:
    def __init__(self, cfg: DegradedRule, blur_threshold: float = 15.0,
                 bad_confirm_s: float = 2.0):
        self.cfg = cfg
        self.blur_threshold = blur_threshold
        self.bad_confirm_s = bad_confirm_s
        self._prev: Optional[np.ndarray] = None
        self._frozen_since: Optional[float] = None
        self._bad_since: Optional[float] = None
        self._event_sent = False

    def check(self, image: np.ndarray, t: float) -> QualityReport:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        tiny = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        brightness = float(tiny.mean())
        sharpness = float(cv2.Laplacian(tiny, cv2.CV_32F).var())
        reasons: List[str] = []
        if brightness < self.cfg.black_level:
            reasons.append("noire")
        elif brightness > self.cfg.saturated_level or (tiny > 250).mean() > 0.9:
            reasons.append("saturée")

        frozen_for = 0.0
        # sous-échantillonnage sans moyenne : le bruit capteur/compression d'un flux vivant
        # reste visible, une image répétée donne une différence quasi nulle
        sample = gray[::6, ::6]
        if self._prev is not None and self._prev.shape == sample.shape and \
                cv2.absdiff(sample, self._prev).mean() < 0.15:
            if self._frozen_since is None:
                self._frozen_since = t
            frozen_for = t - self._frozen_since
            if frozen_for >= self.cfg.frozen_s:
                reasons.append("figée")
        else:
            self._frozen_since = None
        self._prev = sample

        rep = QualityReport(usable=not reasons, reasons=reasons, brightness=brightness,
                            sharpness=sharpness, frozen_for_s=frozen_for)
        if sharpness < self.blur_threshold and not reasons:
            rep.reasons.append("floue")      # signalée mais l'image reste exploitable

        # incident « source dégradée » : une seule fois par épisode, après confirmation
        if not rep.usable:
            if self._bad_since is None:
                self._bad_since = t
            confirm = 0.0 if "figée" in reasons else self.bad_confirm_s
            if not self._event_sent and t - self._bad_since >= confirm:
                rep.degraded_event = ", ".join(reasons)
                self._event_sent = True
        else:
            self._bad_since = None
            self._event_sent = False
        return rep
