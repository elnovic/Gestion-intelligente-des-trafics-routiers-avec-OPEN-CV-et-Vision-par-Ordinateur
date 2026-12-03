"""Lecture de plaque à la demande (BF11, décision D6) avec FastALPR.

La plaque n'est lue que pour une infraction et seulement si le véhicule est assez grand
dans l'image originale (minimisation). Le texte lu passe immédiatement par le coffre
(chiffrement + empreinte) : il n'est jamais renvoyé ni stocké en clair.

FastALPR détecte la plaque (YOLOv9 ONNX) puis lit les caractères. Modèle OCR « global »
(plaques de nombreux pays) par défaut, repli sur le modèle européen s'il est indisponible.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from ..config import PlatesCfg
from ..privacy.vault import PlateVault, VaultKeyMissing
from ..types import Event

log = logging.getLogger(__name__)
Box = Tuple[int, int, int, int]


class PlateReader:
    def __init__(self, cfg: PlatesCfg, vault: Optional[PlateVault] = None):
        self.cfg = cfg
        self.alpr = None
        self.vault = vault
        self.available = False
        self.reason = ""
        if not cfg.enabled:
            self.reason = "désactivée"
            return
        if self.vault is None:
            try:
                self.vault = PlateVault()
            except VaultKeyMissing as exc:
                self.reason = str(exc)
                log.warning("lecture de plaques désactivée : %s", exc)
                return
        try:
            from fast_alpr import ALPR
        except Exception as exc:
            self.reason = f"FastALPR indisponible ({exc.__class__.__name__})"
            log.warning("lecture de plaques désactivée : %s", exc)
            return
        for ocr in dict.fromkeys([cfg.ocr_model, "european-plates-mobile-vit-v2-model"]):
            try:
                self.alpr = ALPR(detector_model=cfg.detector_model, ocr_model=ocr)
                self.available, self.ocr_model = True, ocr
                log.info("lecture de plaques : détecteur %s, OCR %s", cfg.detector_model, ocr)
                break
            except Exception as exc:
                self.reason = f"FastALPR : modèle {ocr} indisponible ({exc.__class__.__name__})"
                log.warning("lecture de plaques : %s", self.reason)

    def detect_plates(self, crop: np.ndarray) -> List[Box]:
        """Boîtes de plaques dans un recadrage (sert aussi au floutage des preuves)."""
        if self.alpr is None:
            return []
        try:
            dets = self.alpr.detector.predict(crop)
        except Exception:
            return []
        boxes = []
        for d in dets:
            b = d.bounding_box
            boxes.append((int(b.x1), int(b.y1), int(b.x2), int(b.y2)))
        return boxes

    def read_for_event(self, ev: Event, original: np.ndarray, scale: float) -> List[Box]:
        """Complète ``ev.plate`` ; renvoie les boîtes de plaques (repère original) à flouter."""
        if not self.available:
            ev.plate = {"status": "disabled", "reason": self.reason}
            return []
        if ev.box is None:
            ev.plate = {"status": "no_vehicle"}
            return []
        x1, y1, x2, y2 = (int(round(v * scale)) for v in ev.box)
        h, w = original.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < self.cfg.min_vehicle_width_px:
            ev.plate = {"status": "too_small", "vehicle_width_px": x2 - x1}
            return []
        ev.plate, boxes = self.read_crop(original[y1:y2, x1:x2], ev.id)
        return [(x1 + a, y1 + b, x1 + c, y1 + d) for a, b, c, d in boxes]

    def read_crop(self, crop: np.ndarray, assoc_id: str) -> Tuple[dict, List[Box]]:
        """Lit la plaque d'un recadrage de véhicule (repère du recadrage). Le texte est
        immédiatement chiffré (lié à ``assoc_id``) : seuls le chiffré et l'empreinte sortent."""
        if not self.available:
            return {"status": "disabled", "reason": self.reason}, []
        if crop.shape[1] < self.cfg.min_vehicle_width_px:
            return {"status": "too_small", "vehicle_width_px": int(crop.shape[1])}, []
        try:
            results = self.alpr.predict(crop)
        except Exception as exc:
            return {"status": "error", "reason": str(exc)}, []
        boxes: List[Box] = []
        best = None
        for r in results:
            b = r.detection.bounding_box
            boxes.append((int(b.x1), int(b.y1), int(b.x2), int(b.y2)))
            if r.ocr is None or not r.ocr.text:
                continue
            conf = r.ocr.confidence
            conf = float(np.mean(conf)) if isinstance(conf, (list, tuple, np.ndarray)) else float(conf)
            if best is None or conf > best[1]:
                best = (r.ocr.text.replace("_", "").strip(), conf)
        if not boxes:
            return {"status": "no_plate"}, []
        if best is None or best[1] < self.cfg.min_confidence:
            return {"status": "unreadable", "confidence": None if best is None else round(best[1], 2)}, boxes
        return {"status": "read", "confidence": round(best[1], 2), **self.vault.protect(best[0], assoc_id)}, boxes
