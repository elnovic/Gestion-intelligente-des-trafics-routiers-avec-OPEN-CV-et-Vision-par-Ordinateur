"""Détection YOLO26 (Ultralytics) accélérée par OpenVINO + suivi ByteTrack.

* Le modèle PyTorch (``yolo26n.pt`` ou ``yolo26s.pt``, classes COCO) est exporté une
  fois au format OpenVINO (dossier ``yolo26n_openvino_model``), puis réutilisé.
* Inférence sur la carte graphique Iris Xe (``xpu``, anciennement ``intel:gpu``) avec repli automatique sur
  le processeur (décision D2).
* Le suivi utilise ByteTrack intégré à Ultralytics (``persist=True`` : un état par
  processus caméra, décision D1).
* Aucun entraînement : les classes voiture (2), moto (3), bus (5), camion (7) et feu
  tricolore (9) existent déjà dans COCO.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from ..config import DetectorCfg
from ..types import Detection, Frame
from .base import DetectorTracker

log = logging.getLogger(__name__)

COCO_TO_CLASS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic_light"}


def export_openvino(model_path: str, imgsz: int = 640, half: bool = True, int8: bool = False,
                    target: Path | None = None) -> Path:
    """Exporte un modèle .pt vers OpenVINO (``python -m vision export``) dans ``<nom>_openvino_<imgsz>``."""
    import shutil
    from ultralytics import YOLO
    out = Path(YOLO(model_path).export(format="openvino", imgsz=imgsz, half=half, int8=int8,
                                       dynamic=False))
    target = Path(target) if target else Path(model_path).with_name(
        f"{Path(model_path).stem}_openvino_{imgsz}{'_int8' if int8 else ''}")
    if out.resolve() != target.resolve():
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(out), str(target))
    log.info("modèle OpenVINO exporté : %s", target)
    return target


class YoloTracker(DetectorTracker):
    name = "yolo"

    def __init__(self, cfg: DetectorCfg):
        super().__init__(cfg)
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # message clair pour l'équipe
            raise RuntimeError("Ultralytics n'est pas installé : pip install -r requirements.txt "
                               "(ou detector.backend: opencv)") from exc
        self._YOLO = YOLO
        path = Path(cfg.model)
        if cfg.openvino and path.suffix == ".pt":
            # un dossier par taille d'entrée : le modèle OpenVINO exporté a une taille fixe
            ov_dir = path.with_name(f"{path.stem}_openvino_{cfg.imgsz}")
            if not ov_dir.exists():
                log.info("export OpenVINO de %s en %d px (première utilisation)...", path, cfg.imgsz)
                export_openvino(str(path), cfg.imgsz, target=ov_dir)
            path = ov_dir
        self._path = path
        self.model = YOLO(str(path), task="detect")
        self.classes = [2, 3, 5, 7] + ([9] if cfg.detect_traffic_lights else [])
        self.devices = self._device_chain(cfg)
        self.device = self.devices[0]

    @staticmethod
    def _device_chain(cfg: DetectorCfg) -> List[str]:
        if not cfg.openvino:
            return [cfg.device if not cfg.device.startswith(("intel", "xpu")) else "cpu"]
        chain = [cfg.device]
        for d in ("xpu", "intel:gpu", "cpu"):   # xpu : nom actuel ; intel:gpu : versions plus anciennes
            if d not in chain:
                chain.append(d)
        return chain

    def reset(self) -> None:
        pred = getattr(self.model, "predictor", None)
        for tr in getattr(pred, "trackers", []) or []:
            tr.reset()

    def _track(self, image):
        return self.model.track(image, persist=True, tracker=self.cfg.tracker, conf=self.cfg.conf,
                                iou=self.cfg.iou, imgsz=self.cfg.imgsz, classes=self.classes,
                                device=self.device, verbose=False)[0]

    def update(self, frame: Frame):
        while True:
            try:
                res = self._track(frame.image)
                break
            except Exception as exc:   # repli automatique GPU -> CPU (D2)
                idx = self.devices.index(self.device)
                if idx + 1 >= len(self.devices):
                    raise
                log.warning("inférence impossible sur %s (%s) ; repli sur %s", self.device, exc,
                            self.devices[idx + 1])
                self.device = self.devices[idx + 1]
                self.model = self._YOLO(str(self._path), task="detect")
        vehicles: List[Detection] = []
        lights: List[Detection] = []
        b = res.boxes
        if b is None or len(b) == 0:
            return vehicles, lights
        xyxy = b.xyxy.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else [None] * len(cls)
        for box, c, p, tid in zip(xyxy, cls, conf, ids):
            name = COCO_TO_CLASS.get(int(c))
            if name is None:
                continue
            det = Detection(tuple(float(v) for v in box), name, float(p),
                            int(tid) if tid is not None else None)
            if name == "traffic_light":
                lights.append(det)
            elif det.track_id is not None:
                vehicles.append(det)
        return vehicles, lights
