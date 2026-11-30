"""Détection + suivi des véhicules.

- YoloTracker  : YOLO26 (COCO) exporté en OpenVINO, suivi ByteTrack/BoT-SORT d'Ultralytics.
                 Aucun entraînement : voiture, moto, bus, camion et feux sont des classes COCO.
- OpenCVTracker : soustraction d'arrière-plan MOG2 + suivi IoU, sans modèle ni PyTorch.
                 Sert aux tests automatiques et de base de comparaison.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DetectorConfig

log = logging.getLogger(__name__)

COCO_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic_light"}
VEHICLES = {"car", "motorcycle", "bus", "truck", "vehicle"}


@dataclass
class Detection:
    bbox: np.ndarray            # x1, y1, x2, y2 (pixels de l'image d'analyse)
    cls: str
    conf: float
    track_id: int | None = None


# ============================================================================ YOLO
def export_openvino(weights: str, imgsz: int = 640) -> str:
    """Exporte un modèle .pt en OpenVINO (une seule fois) et renvoie le dossier."""
    from ultralytics import YOLO

    out = Path(weights).with_suffix("")
    out = out.with_name(out.name + "_openvino_model")
    if out.is_dir():
        return str(out)
    log.info("Export OpenVINO de %s (imgsz=%d)…", weights, imgsz)
    return str(YOLO(weights).export(format="openvino", imgsz=imgsz))


class YoloTracker:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        path = export_openvino(cfg.weights, cfg.imgsz) if cfg.openvino and cfg.weights.endswith(".pt") \
            else cfg.weights
        self.model = YOLO(path, task="detect")
        self.device = cfg.device
        self._probe_device()

    def _probe_device(self) -> None:
        """Bascule sur le processeur si la carte graphique Intel n'est pas disponible."""
        dummy = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), np.uint8)
        for dev in dict.fromkeys([self.device, "intel:cpu", "cpu"]):
            try:
                self.model.predict(dummy, device=dev, imgsz=self.cfg.imgsz, verbose=False)
                if dev != self.device:
                    log.warning("Périphérique %s indisponible, utilisation de %s", self.device, dev)
                self.device = dev
                return
            except Exception as e:  # pilote GPU absent, etc.
                log.debug("Périphérique %s refusé : %s", dev, e)
        raise RuntimeError("Aucun périphérique d'inférence utilisable")

    def __call__(self, image: np.ndarray) -> list[Detection]:
        r = self.model.track(image, persist=True, tracker=self.cfg.tracker, conf=self.cfg.conf,
                             imgsz=self.cfg.imgsz, classes=self.cfg.classes, device=self.device,
                             verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(cls)
        return [Detection(b.astype(float), COCO_NAMES.get(int(c), str(int(c))), float(s),
                          None if i is None else int(i))
                for b, c, s, i in zip(xyxy, cls, conf, ids)]


# ============================================================================ OpenCV
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda m: (m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


class OpenCVTracker:
    """MOG2 + suivi glouton IoU / distance des centres avec prédiction à vitesse constante."""

    def __init__(self, cfg: DetectorConfig):
        p = {"min_area": 400, "max_area": 60000, "history": 500, "var_threshold": 30,
             "learning_rate": 0.0003, "background_ratio": 0.5, "close_kernel": 5,
             "warmup_frames": 10, "min_hits": 3, "max_misses": 10, **cfg.opencv}
        self.p = p
        self.bg = cv2.createBackgroundSubtractorMOG2(p["history"], p["var_threshold"], True)
        self.bg.setBackgroundRatio(p["background_ratio"])
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["close_kernel"],) * 2)
        self.n = 0
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def _detect(self, image: np.ndarray) -> np.ndarray:
        fg = self.bg.apply(cv2.GaussianBlur(image, (5, 5), 0), learningRate=self.p["learning_rate"])
        self.n += 1
        if self.n <= self.p["warmup_frames"]:
            return np.zeros((0, 4))
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            if self.p["min_area"] <= cv2.contourArea(c) <= self.p["max_area"]:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append([x, y, x + w, y + h])
        return np.array(boxes, float).reshape(-1, 4)

    def __call__(self, image: np.ndarray) -> list[Detection]:
        boxes = self._detect(image)
        ids = list(self.tracks)
        pred = np.array([self.tracks[i]["bbox"] + self.tracks[i]["v"] for i in ids]).reshape(-1, 4)
        iou = _iou(pred, boxes)
        cp = (pred[:, :2] + pred[:, 2:]) / 2
        cb = (boxes[:, :2] + boxes[:, 2:]) / 2
        diag = np.hypot(pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1]) + 1e-9
        dist = np.linalg.norm(cp[:, None] - cb[None], axis=2) / diag[:, None] if len(ids) and len(boxes) \
            else np.zeros((len(ids), len(boxes)))
        score = np.where(iou > 0.2, 1 + iou, np.where(dist < 1.0, 1 - dist, -1))
        # interdit les demi-tours instantanés : une piste rapide ne peut pas repartir en sens inverse
        for r, i in enumerate(ids):
            v = self.tracks[i]["v"]
            vc = (v[:2] + v[2:]) / 2
            if np.linalg.norm(vc) > 2 and len(boxes):
                disp = cb - (self.tracks[i]["bbox"][:2] + self.tracks[i]["bbox"][2:]) / 2
                cos = disp @ vc / (np.linalg.norm(disp, axis=1) * np.linalg.norm(vc) + 1e-9)
                score[r, (cos < -0.2) & (np.linalg.norm(disp, axis=1) > 3)] = -1
        used_t, used_d = set(), set()
        for flat in np.argsort(-score, axis=None) if score.size else []:
            r, c = np.unravel_index(flat, score.shape)
            if score[r, c] < 0:
                break
            if r in used_t or c in used_d:
                continue
            tr = self.tracks[ids[r]]
            tr["v"] = 0.6 * (boxes[c] - tr["bbox"]) + 0.4 * tr["v"]
            tr["bbox"], tr["hits"], tr["miss"] = boxes[c], tr["hits"] + 1, 0
            used_t.add(r); used_d.add(c)
        H, W = image.shape[:2]
        for r, i in enumerate(ids):
            if r not in used_t:
                tr = self.tracks[i]
                tr["miss"] += 1
                tr["bbox"] = tr["bbox"] + tr["v"]
                cx, cy = (tr["bbox"][0] + tr["bbox"][2]) / 2, (tr["bbox"][1] + tr["bbox"][3]) / 2
                # piste perdue au-delà du délai, ou sortie de l'image : on l'oublie
                if tr["miss"] > self.p["max_misses"] or not (0 <= cx < W and 0 <= cy < H):
                    del self.tracks[i]
        for c in range(len(boxes)):
            if c not in used_d:
                self.tracks[self.next_id] = {"bbox": boxes[c], "v": np.zeros(4), "hits": 1, "miss": 0}
                self.next_id += 1
        return [Detection(t["bbox"].copy(), "vehicle", 1.0, i) for i, t in self.tracks.items()
                if t["hits"] >= self.p["min_hits"] and t["miss"] == 0]


def build_tracker(cfg: DetectorConfig):
    return YoloTracker(cfg) if cfg.backend == "yolo" else OpenCVTracker(cfg)
