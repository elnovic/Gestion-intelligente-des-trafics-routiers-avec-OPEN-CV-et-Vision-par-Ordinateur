"""Preuves floutées (BF10) : extrait vidéo avant/après et vignette pour chaque événement.

Un tampon circulaire garde les dernières secondes de chaque caméra. À chaque événement,
l'extrait [t - pre, t + post] est écrit en arrière-plan. Les plaques sont floutées dans
chaque image AVANT écriture sur le disque (BNF6) :
  * boîtes de plaques détectées par FastALPR lorsqu'elles sont disponibles ;
  * et, systématiquement, la zone basse et centrale de chaque véhicule, où se trouvent
    les plaques avant et arrière (filet de sécurité si le détecteur manque une plaque).
"""
from __future__ import annotations

import logging
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import EvidenceCfg
from ..types import EVENT_LABELS_FR, Event

log = logging.getLogger(__name__)
Box = Tuple[float, float, float, float]


def pixelate(img: np.ndarray, box: Box, block: int = 8) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)),
                       interpolation=cv2.INTER_LINEAR)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(
        cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (0, 0), 3)


def plate_zone(box: Box) -> Box:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (x1 + 0.15 * w, y1 + 0.55 * h, x2 - 0.15 * w, y2 + 0.02 * h)


def anonymize(img: np.ndarray, vehicle_boxes: List[Box], plate_boxes: List[Box]) -> np.ndarray:
    out = img.copy()
    for b in vehicle_boxes:
        pixelate(out, plate_zone(b))
    for b in plate_boxes:
        x1, y1, x2, y2 = b
        mx, my = 0.15 * (x2 - x1), 0.3 * (y2 - y1)
        pixelate(out, (x1 - mx, y1 - my, x2 + mx, y2 + my), block=6)
    return out


@dataclass
class _Buffered:
    t: float
    image: np.ndarray
    vehicles: List[Box]


@dataclass
class _Pending:
    event: Event
    end_t: float
    frames: List[_Buffered]
    plate_boxes: List[Box] = field(default_factory=list)
    event_frame: Optional[_Buffered] = None
    a2e: float = 1.0


class EvidenceRecorder:
    def __init__(self, camera_id: str, cfg: EvidenceCfg, fps: float,
                 on_ready: Optional[Callable[[str, Dict], None]] = None):
        self.camera_id = camera_id
        self.cfg = cfg
        self.fps = max(1.0, fps)
        self.on_ready = on_ready
        self.buffer: Deque[_Buffered] = deque()
        self.pending: List[_Pending] = []
        self.root = Path(cfg.dir)
        self._threads: List[threading.Thread] = []
        self._scale = 1.0
        self.a2e = 1.0      # facteur image d'analyse -> image de preuve

    def _shrink(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        if w <= self.cfg.max_width:
            return img, 1.0
        s = self.cfg.max_width / w
        return cv2.resize(img, (self.cfg.max_width, int(h * s)), interpolation=cv2.INTER_AREA), s

    def push(self, t: float, original: np.ndarray, vehicle_boxes_original: List[Box],
             analysis_scale: float = 1.0) -> None:
        """``analysis_scale`` : facteur image originale / image d'analyse."""
        if not self.cfg.enabled:
            return
        img, s = self._shrink(original)
        self._scale = s
        self.a2e = analysis_scale * s
        boxes = [tuple(v * s for v in b) for b in vehicle_boxes_original]
        item = _Buffered(t, img, boxes)
        self.buffer.append(item)
        while self.buffer and t - self.buffer[0].t > self.cfg.pre_s:
            self.buffer.popleft()
        for p in self.pending:
            p.frames.append(item)
        done = [p for p in self.pending if t >= p.end_t]
        for p in done:
            self.pending.remove(p)
            self._write_async(p)

    def trigger(self, ev: Event, plate_boxes_original: List[Box]) -> None:
        if not self.cfg.enabled:
            ev.evidence = {"status": "disabled"}
            return
        day = datetime.fromtimestamp(ev.timestamp).strftime("%Y%m%d")
        rel = Path(self.camera_id) / day / ev.id
        ext = "webm" if self.cfg.codec == "VP80" else "mp4"
        ev.evidence = {"status": "pending", "clip": f"{rel}.{ext}", "thumbnail": f"{rel}.jpg"}
        s = self._scale
        p = _Pending(ev, ev.t + self.cfg.post_s, list(self.buffer),
                     [tuple(v * s for v in b) for b in plate_boxes_original])
        p.event_frame = self.buffer[-1] if self.buffer else None
        p.a2e = self.a2e
        self.pending.append(p)

    def flush(self) -> None:
        for p in self.pending:
            self._write_async(p)
        self.pending.clear()
        for th in self._threads:
            th.join()
        self._threads.clear()

    def _write_async(self, p: _Pending) -> None:
        th = threading.Thread(target=self._write, args=(p,), daemon=True)
        th.start()
        self._threads = [x for x in self._threads if x.is_alive()] + [th]

    def _write(self, p: _Pending) -> None:
        ev = p.event
        try:
            clip = self.root / ev.evidence["clip"]
            thumb = self.root / ev.evidence["thumbnail"]
            clip.parent.mkdir(parents=True, exist_ok=True)
            frames = p.frames
            if frames:
                h, w = frames[0].image.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*self.cfg.codec)
                vw = cv2.VideoWriter(str(clip), fourcc, self.fps, (w, h))
                for f in frames:
                    img = anonymize(f.image, f.vehicles, p.plate_boxes if f is p.event_frame else [])
                    if f.image.shape[:2] == (h, w):
                        self._annotate(img, ev, f is p.event_frame, p.a2e)
                        vw.write(img)
                vw.release()
            ef = p.event_frame or (frames[-1] if frames else None)
            if ef is not None:
                img = anonymize(ef.image, ef.vehicles, p.plate_boxes)
                self._annotate(img, ev, True, p.a2e)
                cv2.imwrite(str(thumb), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            ev.evidence["status"] = "ready"
            ev.evidence["frames"] = len(frames)
        except Exception as exc:  # une preuve manquante ne doit pas arrêter le moteur
            log.exception("écriture de preuve impossible")
            ev.evidence["status"] = f"error: {exc}"
        if self.on_ready:
            self.on_ready(ev.id, dict(ev.evidence))

    def _annotate(self, img: np.ndarray, ev: Event, highlight: bool, s: float) -> None:
        label = EVENT_LABELS_FR.get(ev.type, ev.type)
        if ev.speed_kmh is not None and ev.type == "speeding":
            label += f" {ev.speed_kmh:.0f} km/h"
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, f"{self.camera_id} | {label} | {datetime.fromtimestamp(ev.timestamp):%Y-%m-%d %H:%M:%S}",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if highlight and ev.box is not None:
            x1, y1, x2, y2 = (int(v * s) for v in ev.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)


def purge_evidence(root: str | Path, retention_days: int) -> int:
    """Supprime les preuves plus anciennes que la durée de conservation ; renvoie le nombre de dossiers."""
    root = Path(root)
    if not root.exists():
        return 0
    limit = time.time() - retention_days * 86400
    n = 0
    for day_dir in root.glob("*/*"):
        if day_dir.is_dir() and day_dir.stat().st_mtime < limit:
            shutil.rmtree(day_dir, ignore_errors=True)
            n += 1
    return n
