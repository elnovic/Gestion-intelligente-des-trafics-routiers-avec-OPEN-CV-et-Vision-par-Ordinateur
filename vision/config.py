"""Configuration d'une caméra (une fiche YAML par caméra), validée par pydantic."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Point = tuple[float, float]


class DetectorConfig(BaseModel):
    backend: Literal["yolo", "opencv"] = "yolo"      # opencv = MOG2, pour tests sans modèle
    weights: str = "yolo26n.pt"
    openvino: bool = True                           # export + inférence OpenVINO
    device: str = "intel:gpu"                       # intel:gpu | intel:cpu | cpu
    imgsz: int = 640
    conf: float = 0.30
    tracker: str = "bytetrack.yaml"                 # bytetrack.yaml | botsort.yaml
    # classes COCO : 2 voiture, 3 moto, 5 bus, 7 camion, 9 feu tricolore
    classes: list[int] = [2, 3, 5, 7, 9]
    opencv: dict = Field(default_factory=dict)      # paramètres du backend opencv


class CalibrationConfig(BaseModel):
    image_points: list[Point]
    world_points: list[Point]                       # en mètres, repère au sol

    @model_validator(mode="after")
    def _check(self):
        if len(self.image_points) < 4 or len(self.image_points) != len(self.world_points):
            raise ValueError("calibration : au moins 4 couples de points image/sol")
        return self


class LineConfig(BaseModel):
    name: str
    p1: Point
    p2: Point
    stop_line_for_light: str | None = None          # nom du feu surveillé (infraction feu rouge)


class ZoneConfig(BaseModel):
    name: str
    polygon: list[Point]
    kind: Literal["lane", "no_stopping"] = "lane"
    # sens normal de circulation, en image : deux points le long du flux
    flow: tuple[Point, Point] | None = None
    speed_limit_kmh: float | None = None
    stop_is_incident: bool = False                  # True sur autoroute : un arrêt est anormal
    level_thresholds: tuple[float, float] = (0.15, 0.35)


class TrafficLightConfig(BaseModel):
    name: str
    roi: tuple[int, int, int, int]                  # x1, y1, x2, y2 : zone où se trouve le feu


class RulesConfig(BaseModel):
    speeding_tolerance_kmh: float = 5.0
    speeding_min_duration_s: float = 1.0
    stopped_speed_kmh: float = 3.0
    stopped_incident_s: float = 30.0
    no_stopping_s: float = 10.0
    wrong_way_min_m: float = 8.0
    congestion_speed_kmh: float = 15.0
    congestion_occupancy: float = 0.35
    congestion_min_s: float = 60.0


class EvidenceConfig(BaseModel):
    enabled: bool = True
    pre_s: float = 5.0
    post_s: float = 5.0
    out_dir: str = "outputs/evidence"


class PlatesConfig(BaseModel):
    enabled: bool = True
    detector_model: str = "yolo-v9-t-384-license-plate-end2end"
    ocr_model: str = "european-plates-mobile-vit-v2-model"
    min_vehicle_width_px: int = 220                 # en dessous, la plaque est illisible
    country_regex: str = r"^[A-Z]{2}-?\d{3}-?[A-Z]{2}$"   # format SIV français


class CameraConfig(BaseModel):
    id: str
    name: str = ""
    source: str
    target_fps: float = 6.0
    analysis_width: int = 960
    anchor: Literal["bottom", "center"] = "bottom"
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    calibration: CalibrationConfig | None = None
    lines: list[LineConfig] = []
    zones: list[ZoneConfig] = []
    traffic_lights: list[TrafficLightConfig] = []
    rules: RulesConfig = Field(default_factory=RulesConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    plates: PlatesConfig = Field(default_factory=PlatesConfig)
    scene_monitor: bool = True
    playback: Literal["realtime", "fast"] = "fast"  # pour les fichiers

    @classmethod
    def load(cls, path: str | Path) -> "CameraConfig":
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))
