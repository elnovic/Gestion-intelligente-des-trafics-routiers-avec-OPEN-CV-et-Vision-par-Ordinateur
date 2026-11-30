"""Détecteurs de véhicules.

- YOLODetector : deep learning (Ultralytics YOLO), robuste, classes voiture/moto/bus/camion.
- MOG2Detector : soustraction d'arrière-plan OpenCV pure, sans GPU ni modèle,
  utile pour caméra fixe, prototypage et machines sans PyTorch.
"""
from __future__ import annotations

import cv2
import numpy as np

from .types import Detection

# Indices COCO -> nom de classe
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class MOG2Detector:
    def __init__(self, min_area: int = 400, max_area: int = 60000, history: int = 300,
                 var_threshold: float = 25.0, learning_rate: float = -1.0,
                 roi: list[list[int]] | None = None, warmup_frames: int = 30,
                 background_ratio: float = 0.9, close_kernel: int = 7, close_iter: int = 2):
        """background_ratio < 0.9 : un véhicule arrêté (file au feu rouge) met plus
        longtemps à être absorbé dans le fond ; essentiel pour mesurer les files."""
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold,
                                                     detectShadows=True)
        self.bg.setBackgroundRatio(background_ratio)
        self.min_area, self.max_area = min_area, max_area
        self.lr = learning_rate
        self.roi = np.array(roi, np.int32) if roi else None
        self._mask = None
        self.warmup = warmup_frames
        self._n = 0
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # fermeture morphologique : recolle les morceaux d'un véhicule, mais un noyau
        # trop grand fusionne des véhicules à l'arrêt pare-chocs contre pare-chocs
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        self.close_iter = close_iter

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        fg = self.bg.apply(blur, learningRate=self.lr)
        self._n += 1
        if self._n <= self.warmup:
            return []
        # MOG2 marque les ombres à 127 : on ne garde que le premier plan franc (255)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        if self.roi is not None:
            if self._mask is None or self._mask.shape != fg.shape:
                self._mask = np.zeros_like(fg)
                cv2.fillPoly(self._mask, [self.roi], 255)
            fg = cv2.bitwise_and(fg, self._mask)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close, iterations=self.close_iter)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            a = cv2.contourArea(c)
            if self.min_area <= a <= self.max_area:
                x, y, w, h = cv2.boundingRect(c)
                dets.append(Detection(np.array([x, y, x + w, y + h], float), 1.0, "vehicle"))
        return dets


class YOLODetector:
    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.35, iou: float = 0.5,
                 imgsz: int = 640, device: str | None = None,
                 classes: dict[int, str] | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError("Ultralytics absent : `pip install ultralytics` "
                              "ou utilisez detector.type: mog2") from e
        self.model = YOLO(weights)
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.classes = classes or COCO_VEHICLES

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 classes=list(self.classes), device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        return [Detection(b.astype(float), float(c), self.classes.get(k, str(k)))
                for b, c, k in zip(xyxy, confs, clss)]


def build_detector(cfg: dict):
    kind = cfg.get("type", "yolo").lower()
    params = {k: v for k, v in cfg.items() if k != "type"}
    if kind == "yolo":
        return YOLODetector(**params)
    if kind == "mog2":
        return MOG2Detector(**params)
    raise ValueError(f"Détecteur inconnu : {kind}")
