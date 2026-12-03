"""Journal des passages : une fiche par véhicule qui franchit une ligne de comptage.

Chaque fiche réunit ce que le système sait du véhicule : heure, ligne, SENS (libellé de la
fiche caméra), TYPE (voiture, moto, bus, camion), VITESSE (si la caméra est calibrée) et
PLAQUE. La plaque est lue sur la meilleure vue du véhicule (le plus grand cadre vu jusqu'au
passage, dans l'image originale en pleine résolution), dans un fil séparé pour ne pas
ralentir l'analyse. Le texte est chiffré immédiatement ; la vignette enregistrée a la plaque
pixellisée. Rien n'est stocké en clair.
"""
from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


def pixelate(img: np.ndarray, box, block: int = 6) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)), interpolation=cv2.INTER_LINEAR)
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


class PassageRecorder:
    def __init__(self, camera_id: str, publisher, plates, out_dir: str | Path, labels: Dict[str, Tuple[str, str]]):
        self.cid = camera_id
        self.publisher = publisher
        self.plates = plates
        self.dir = Path(out_dir) / camera_id / "passages"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.labels = labels                     # ligne -> (libellé sens +, libellé sens -)
        self.best: Dict[int, Tuple[float, np.ndarray]] = {}
        self.direction_label: Dict[int, str] = {}  # piste -> sens (affiché sur l'image)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"plaques-{camera_id}")
        self.n = 0

    def observe(self, tracks, frame) -> None:
        """Garde, pour chaque piste, le recadrage de sa plus grande vue (pleine résolution)."""
        H, W = frame.original.shape[:2]
        for tr in tracks:
            x1, y1, x2, y2 = tr.last.box
            area = (x2 - x1) * (y2 - y1)
            prev = self.best.get(tr.id)
            if prev is not None and area < prev[0] * 1.15:
                continue
            s = frame.scale
            mx, my = 0.06 * (x2 - x1), 0.06 * (y2 - y1)
            a, b = max(0, int((x1 - mx) * s)), max(0, int((y1 - my) * s))
            c, d = min(W, int((x2 + mx) * s)), min(H, int((y2 + my) * s))
            if c - a > 8 and d - b > 8:
                self.best[tr.id] = (area, frame.original[b:d, a:c].copy())

    def forget(self, alive_ids) -> None:
        alive = set(alive_ids)
        for tid in [t for t in self.best if t not in alive]:
            self.best.pop(tid, None)
        if len(self.direction_label) > 2000:
            self.direction_label = {k: v for k, v in self.direction_label.items() if k in alive}

    def on_crossing(self, crossing, wall_ts: Optional[float] = None) -> dict:
        pos, neg = self.labels.get(crossing.line_id, ("sens +", "sens -"))
        label = pos if crossing.direction > 0 else neg
        self.direction_label[crossing.track_id] = label
        rec = {"id": uuid.uuid4().hex[:16], "camera_id": self.cid, "ts": wall_ts or time.time(),
               "t": round(crossing.t, 2), "line": crossing.line_id, "direction": label,
               "direction_sign": crossing.direction, "cls": crossing.cls, "track_id": crossing.track_id,
               "speed_kmh": None if crossing.speed_kmh is None else round(float(crossing.speed_kmh), 1)}
        best = self.best.get(crossing.track_id)
        crop = None if best is None else best[1]
        self.n += 1
        self.pool.submit(self._finish, rec, crop)
        return rec

    def _finish(self, rec: dict, crop: Optional[np.ndarray]) -> None:
        try:
            plate, boxes = ({"status": "no_image"}, []) if crop is None else self.plates.read_crop(crop, rec["id"])
            rec["plate"] = plate
            if crop is not None:
                thumb = crop.copy()
                for bx in boxes:                       # plaque pixellisée sur la vignette
                    pixelate(thumb, bx)
                k = min(1.0, 320.0 / max(1, thumb.shape[1]))
                if k < 1:
                    thumb = cv2.resize(thumb, (int(thumb.shape[1] * k), int(thumb.shape[0] * k)),
                                       interpolation=cv2.INTER_AREA)
                path = self.dir / f"{rec['id']}.jpg"
                cv2.imwrite(str(path), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
                rec["thumb"] = path.name
                rec["vehicle_width_px"] = int(crop.shape[1])
        except Exception as exc:                       # jamais bloquant pour l'analyse
            log.warning("[%s] passage %s : %s", self.cid, rec["id"], exc)
            rec.setdefault("plate", {"status": "error", "reason": str(exc)})
        self.publisher.passage(rec)

    def close(self) -> None:
        self.pool.shutdown(wait=True)
