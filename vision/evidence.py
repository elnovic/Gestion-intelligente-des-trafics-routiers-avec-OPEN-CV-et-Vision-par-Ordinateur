"""Preuves : tampon circulaire des dernières secondes, extraits avant/après l'événement, floutés.

Aucune image non floutée n'est écrite sur le disque (décision D7). Les plaques sont floutées
grâce au détecteur de plaques s'il est disponible, sinon par une bande sur le bas de chaque
véhicule (là où se trouvent les plaques avant et arrière).
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)


def blur_regions(img: np.ndarray, boxes, k: int = 31) -> np.ndarray:
    out = img.copy()
    h, w = img.shape[:2]
    for b in boxes:
        x1, y1, x2, y2 = np.clip(np.asarray(b, float), 0, [w, h, w, h]).astype(int)
        if x2 - x1 > 2 and y2 - y1 > 2:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def plate_band(vehicle_boxes) -> list[np.ndarray]:
    """Repli sans détecteur de plaques : bas de chaque véhicule (35 % de la hauteur)."""
    out = []
    for x1, y1, x2, y2 in vehicle_boxes:
        out.append(np.array([x1, y2 - 0.35 * (y2 - y1), x2, y2]))
    return out


class EvidenceRecorder:
    def __init__(self, camera_id: str, out_dir: str, fps: float, pre_s: float, post_s: float,
                 plate_detector: Callable[[np.ndarray], list] | None = None):
        self.cam, self.fps, self.pre, self.post = camera_id, fps, pre_s, post_s
        self.dir = Path(out_dir) / camera_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.plate_detector = plate_detector
        self.buf: deque = deque(maxlen=int((pre_s + post_s + 2) * fps))
        self.pending: list[dict] = []

    def push(self, t: float, full: np.ndarray, vehicle_boxes_full: list) -> None:
        self.buf.append((t, full, vehicle_boxes_full))
        ready = [p for p in self.pending if t >= p["t"] + self.post]
        for p in ready:
            self.pending.remove(p)
            frames = [f for f in self.buf if p["t"] - self.pre <= f[0] <= p["t"] + self.post]
            threading.Thread(target=self._write, args=(p, frames), daemon=True).start()

    def request(self, event_id: str, t: float, highlight_box_full=None) -> tuple[str, str]:
        """Programme un extrait ; renvoie (chemin vidéo, chemin vignette)."""
        clip = str(self.dir / f"{event_id}.mp4")
        thumb = str(self.dir / f"{event_id}.jpg")
        self.pending.append({"id": event_id, "t": t, "clip": clip, "thumb": thumb, "box": highlight_box_full})
        return clip, thumb

    def _anonymize(self, img: np.ndarray, vboxes) -> np.ndarray:
        boxes = self.plate_detector(img) if self.plate_detector else []
        return blur_regions(img, boxes if len(boxes) else plate_band(vboxes))

    def _write(self, p: dict, frames: list) -> None:
        if not frames:
            return
        try:
            h, w = frames[0][1].shape[:2]
            vw = cv2.VideoWriter(p["clip"], cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            best = min(frames, key=lambda f: abs(f[0] - p["t"]))
            for t, img, vboxes in frames:
                safe = self._anonymize(img, vboxes)
                if p["box"] is not None and abs(t - p["t"]) <= 1.0:
                    x1, y1, x2, y2 = np.asarray(p["box"]).astype(int)
                    cv2.rectangle(safe, (x1, y1), (x2, y2), (0, 0, 255), 3)
                if img.shape[:2] == (h, w):
                    vw.write(safe)
                if t == best[0]:
                    cv2.imwrite(p["thumb"], safe)
            vw.release()
        except Exception:
            log.exception("[%s] écriture de la preuve %s impossible", self.cam, p["id"])

    def flush(self) -> None:
        """Fin de flux : écrit les extraits en attente avec ce qui est disponible."""
        for p in list(self.pending):
            frames = [f for f in self.buf if f[0] >= p["t"] - self.pre]
            self._write(p, frames)
        self.pending.clear()
