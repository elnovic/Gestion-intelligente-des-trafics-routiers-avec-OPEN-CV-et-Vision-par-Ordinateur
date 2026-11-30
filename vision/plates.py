"""Lecture de plaques à la demande (FastALPR) et coffre-fort des plaques (HMAC + AES-GCM).

La lecture n'est lancée que sur une infraction, sur l'image pleine résolution, et seulement
si le véhicule est assez grand pour que la plaque soit lisible (décision D6).
Le texte n'est jamais stocké en clair (décision D7).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import re

import numpy as np

from .config import PlatesConfig

log = logging.getLogger(__name__)


class PlateVault:
    """Empreinte HMAC-SHA256 (recherche, doublons) + texte chiffré AES-256-GCM (lecture autorisée)."""

    def __init__(self, key_b64: str | None = None):
        key_b64 = key_b64 or os.environ.get("TRAFIC_PLATE_KEY")
        if not key_b64:
            log.warning("TRAFIC_PLATE_KEY absente : clé temporaire (plaques illisibles après redémarrage)")
            key = os.urandom(32)
        else:
            key = base64.b64decode(key_b64)
        if len(key) != 32:
            raise ValueError("TRAFIC_PLATE_KEY doit faire 32 octets encodés en base64")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        self._aes = AESGCM(key)
        self._hkey = hashlib.sha256(b"hmac|" + key).digest()

    @staticmethod
    def normalize(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def fingerprint(self, text: str) -> str:
        return hmac.new(self._hkey, self.normalize(text).encode(), hashlib.sha256).hexdigest()

    def encrypt(self, text: str) -> str:
        nonce = os.urandom(12)
        return base64.b64encode(nonce + self._aes.encrypt(nonce, text.encode(), None)).decode()

    def decrypt(self, token: str) -> str:
        raw = base64.b64decode(token)
        return self._aes.decrypt(raw[:12], raw[12:], None).decode()

    @staticmethod
    def new_key() -> str:
        return base64.b64encode(os.urandom(32)).decode()


class PlateReader:
    def __init__(self, cfg: PlatesConfig, vault: PlateVault):
        self.cfg, self.vault = cfg, vault
        self.regex = re.compile(cfg.country_regex)
        self.alpr = None
        if cfg.enabled:
            try:
                from fast_alpr import ALPR

                self.alpr = ALPR(detector_model=cfg.detector_model, ocr_model=cfg.ocr_model)
            except Exception as e:
                log.warning("FastALPR indisponible (%s) : lecture de plaques désactivée", e)

    def read(self, full: np.ndarray, bbox_full: np.ndarray) -> dict:
        """Lit la plaque dans la boîte du véhicule (coordonnées pleine résolution)."""
        if self.alpr is None:
            return {"plate_status": "desactivee"}
        x1, y1, x2, y2 = np.clip(bbox_full, 0, [full.shape[1], full.shape[0]] * 2).astype(int)
        if x2 - x1 < self.cfg.min_vehicle_width_px:
            return {"plate_status": "source_floue"}
        crop = full[y1:y2, x1:x2]
        best = None
        for r in self.alpr.predict(crop):
            if r.ocr is None or not r.ocr.text:
                continue
            conf = float(np.mean(r.ocr.confidence)) if np.ndim(r.ocr.confidence) else float(r.ocr.confidence)
            if best is None or conf > best[1]:
                best = (r.ocr.text, conf)
        if best is None:
            return {"plate_status": "non_lue"}
        text = self.vault.normalize(best[0])
        return {"plate_status": "lue", "plate_hmac": self.vault.fingerprint(text),
                "plate_cipher": self.vault.encrypt(text),
                "plate_confidence": round(best[1], 3),
                "plate_format_ok": bool(self.regex.match(text) or self.regex.match(best[0]))}

    def plate_boxes(self, image: np.ndarray) -> list[np.ndarray]:
        """Boîtes de plaques dans une image (pour le floutage des preuves)."""
        if self.alpr is None:
            return []
        try:
            dets = self.alpr.detector.predict(image)
            return [np.array([d.bounding_box.x1, d.bounding_box.y1, d.bounding_box.x2, d.bounding_box.y2])
                    for d in dets]
        except Exception:
            return []
