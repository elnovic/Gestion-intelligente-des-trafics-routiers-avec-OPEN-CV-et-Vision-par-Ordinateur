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

import numpy as np
from typing import List

from ..config import DetectorCfg
from ..types import Detection, Frame
from .base import DetectorTracker

log = logging.getLogger(__name__)

COCO_TO_CLASS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic_light"}
VEHICLE_IDS = {2, 3, 5, 7}


def nested_keep(xyxy: np.ndarray, cls: np.ndarray, thr: float) -> np.ndarray:
    """Indices à garder : un cadre de véhicule contenu à ``thr`` ou plus dans un cadre de véhicule
    plus grand est supprimé (cabine et camion entier, partie d'un véhicule long coupé par le bord).
    Les feux tricolores ne sont pas concernés."""
    n = len(xyxy)
    keep = np.ones(n, bool)
    if thr <= 0 or n < 2:
        return np.arange(n)
    area = (xyxy[:, 2] - xyxy[:, 0]).clip(0) * (xyxy[:, 3] - xyxy[:, 1]).clip(0)
    order = np.argsort(-area)
    for a_i, i in enumerate(order):
        if not keep[i] or int(cls[i]) not in VEHICLE_IDS:
            continue
        for j in order[a_i + 1:]:
            if not keep[j] or int(cls[j]) not in VEHICLE_IDS or area[j] <= 0:
                continue
            w = min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0])
            h = min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1])
            if w > 0 and h > 0 and (w * h) / area[j] >= thr:
                keep[j] = False
    return np.nonzero(keep)[0]


def rider_keep(xyxy: np.ndarray, cls: np.ndarray, thr: float = 0.3) -> np.ndarray:
    """Indices à garder : une personne qui recouvre un véhicule (conducteur, passager, motard déjà
    détecté avec sa moto) ou un vélo (cycliste : ne doit pas devenir une « moto ») est supprimée ;
    les vélos eux-mêmes sont retirés (ils ne sont pas comptés)."""
    n = len(xyxy)
    keep = np.array([int(c) != 1 for c in cls], bool)
    veh = [i for i in range(n) if int(cls[i]) in VEHICLE_IDS or int(cls[i]) == 1]
    for j in range(n):
        if int(cls[j]) != 0:
            continue
        a = max(xyxy[j, 2] - xyxy[j, 0], 0) * max(xyxy[j, 3] - xyxy[j, 1], 0)
        for i in veh:
            w = min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0])
            h = min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1])
            if a > 0 and w > 0 and h > 0 and w * h / a >= thr:
                keep[j] = False
                break
    return np.nonzero(keep)[0]


def openvino_dir(model_path, imgsz: int, int8: bool = False) -> Path:
    p = Path(model_path)
    return p.with_name(f"{p.stem}_{imgsz}{'_int8' if int8 else ''}_openvino_model")


def export_openvino(model_path: str, imgsz: int = 640, half: bool = True, int8: bool = False,
                    target: Path | None = None) -> Path:
    """Exporte un modèle .pt vers OpenVINO (``python -m vision export``) dans ``<nom>_<imgsz>_openvino_model``."""
    import shutil
    from ultralytics import YOLO
    out = Path(YOLO(model_path).export(format="openvino", imgsz=imgsz, half=half, int8=int8,
                                       dynamic=False))
    target = Path(target) if target else openvino_dir(model_path, imgsz, int8)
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
            # un dossier par taille d'entrée (le modèle exporté a une taille fixe) ; Ultralytics
            # ne reconnaît un modèle OpenVINO que si le dossier se termine par « _openvino_model »
            ov_dir = openvino_dir(path, cfg.imgsz)
            if not ov_dir.exists():
                log.info("export OpenVINO de %s en %d px (première utilisation)...", path, cfg.imgsz)
                export_openvino(str(path), cfg.imgsz, target=ov_dir)
            path = ov_dir
        self._path = path
        self.model = YOLO(str(path), task="detect")
        self.classes = [2, 3, 5, 7] + ([9] if cfg.detect_traffic_lights else []) + ([0, 1] if cfg.riders else [])
        self._install_nested_filter()
        self.devices = self._device_chain(cfg)
        self.device = self.devices[0]
        self._announced = False

    def _install_nested_filter(self) -> None:
        """Filtre des cadres imbriqués AVANT le suivi : le doublon ne crée pas de seconde piste.

        Ultralytics appelle ses rappels dans l'ordre d'ajout ; celui-ci, ajouté avant le premier
        ``track()``, passe donc avant la mise à jour de ByteTrack. En cas d'incompatibilité de
        version, le filtre est appliqué après le suivi (voir ``update``).
        """
        self._prefilter_ok = False
        if self.cfg.containment_thr <= 0 and not self.cfg.riders:
            return
        thr = self.cfg.containment_thr
        riders = self.cfg.riders

        def _cb(predictor):
            try:
                for i, r in enumerate(predictor.results):
                    b = r.boxes
                    if b is None or len(b) < 2:
                        continue
                    xy, cl = b.xyxy.cpu().numpy(), b.cls.cpu().numpy()
                    keep = nested_keep(xy, cl, thr)
                    if riders:
                        keep = keep[rider_keep(xy[keep], cl[keep])]
                    if len(keep) < len(b):
                        predictor.results[i] = r[keep.tolist()]
                self._prefilter_ok = True
            except Exception as exc:            # ne jamais bloquer l'analyse
                if not getattr(self, "_prefilter_warned", False):
                    self._prefilter_warned = True
                    log.warning("filtre des cadres imbriqués avant suivi indisponible (%s) : "
                                "appliqué après le suivi", exc)
        try:
            self.model.add_callback("on_predict_postprocess_end", _cb)
        except Exception as exc:
            log.warning("rappel Ultralytics non installé (%s)", exc)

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
                                agnostic_nms=self.cfg.agnostic_nms, device=self.device, verbose=False)[0]

    def update(self, frame: Frame):
        while True:
            try:
                res = self._track(frame.image)
                if not self._announced:
                    self._announced = True
                    log.warning("détection YOLO active : modèle %s, périphérique « %s », NMS sans catégorie %s, "
                                "cadres imbriqués >= %.2f supprimés (%s), vote de catégorie « %s », motards %s",
                                self._path, self.device,
                                "oui" if self.cfg.agnostic_nms else "non", self.cfg.containment_thr,
                                "avant le suivi" if self._prefilter_ok else "après le suivi",
                                self.cfg.class_vote, "oui" if self.cfg.riders else "non")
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
        if self.cfg.containment_thr > 0:     # filet de sécurité (et cas où le filtre avant suivi manque)
            keep = nested_keep(xyxy, cls, self.cfg.containment_thr)
            xyxy, cls, conf = xyxy[keep], cls[keep], conf[keep]
            ids = [ids[i] for i in keep]
        if self.cfg.riders:
            keep = rider_keep(xyxy, cls)
            xyxy, cls, conf = xyxy[keep], cls[keep], conf[keep]
            ids = [ids[i] for i in keep]
        for box, c, p, tid in zip(xyxy, cls, conf, ids):
            name = "person" if int(c) == 0 and self.cfg.riders else COCO_TO_CLASS.get(int(c))
            if name is None:
                continue
            det = Detection(tuple(float(v) for v in box), name, float(p),
                            int(tid) if tid is not None else None)
            if name == "traffic_light":
                lights.append(det)
            elif det.track_id is not None:
                vehicles.append(det)
        return vehicles, lights
