"""Interface commune des backends de détection + suivi (décision D8)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from ..config import DetectorCfg
from ..geometry.calibration import GroundCalibration
from ..types import Detection, Frame


class DetectorTracker(ABC):
    name = "base"

    def __init__(self, cfg: DetectorCfg):
        self.cfg = cfg
        self.calibration: Optional[GroundCalibration] = None

    def set_calibration(self, cal: Optional[GroundCalibration]) -> None:
        self.calibration = cal

    @abstractmethod
    def update(self, frame: Frame) -> Tuple[List[Detection], List[Detection]]:
        """Renvoie (véhicules suivis avec identifiant, feux tricolores détectés)."""

    def reset(self) -> None:
        """Réinitialise tout l'état interne (après un déplacement de caméra)."""

    def reset_tracks(self) -> None:
        """Repart d'un suivi vierge (après une coupure du flux) sans réapprendre la scène."""
        self.reset()


def build_detector(cfg: DetectorCfg) -> DetectorTracker:
    if cfg.backend == "yolo":
        from .yolo_tracker import YoloTracker
        return YoloTracker(cfg)
    from .opencv_detector import OpenCVDetector
    return OpenCVDetector(cfg)
