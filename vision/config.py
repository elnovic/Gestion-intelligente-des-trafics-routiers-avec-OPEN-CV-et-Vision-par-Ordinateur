"""Fiche YAML d'une caméra (décision D5) : chargement et validation stricte.

Toutes les coordonnées (voies, lignes, zones, ROI des feux, points de calibration)
sont exprimées dans le repère de l'image d'analyse réduite (largeur `analysis.width`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = Tuple[float, float]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_polygon(pts: List[Point]) -> List[Point]:
    if len(pts) < 3:
        raise ValueError("un polygone doit avoir au moins 3 points")
    return pts


def _check_segment(pts: List[Point]) -> List[Point]:
    if len(pts) != 2:
        raise ValueError("un segment doit avoir exactement 2 points")
    if pts[0] == pts[1]:
        raise ValueError("les deux extrémités du segment sont identiques")
    return pts


class SourceCfg(_Strict):
    uri: str = Field(..., description="Fichier, index webcam ('0'), URL HLS (.m3u8) ou RTSP")
    kind: Literal["auto", "file", "webcam", "hls", "rtsp"] = "auto"
    mode: Literal["live", "fast"] = Field(
        "live", description="live : dernière image disponible (D3) ; fast : toutes les images, "
        "horodatage vidéo, résultats reproductibles (BNF7)")
    target_fps: float = Field(6.0, gt=0, le=30)
    reconnect_min_s: float = 1.0
    reconnect_max_s: float = 60.0
    offline_after_attempts: int = 8
    loop: bool = False


class AnalysisCfg(_Strict):
    width: int = Field(960, ge=320, le=1920)


class DetectorCfg(_Strict):
    backend: Literal["yolo", "opencv"] = "yolo"
    model: str = "yolo26n.pt"
    openvino: bool = True
    device: str = "xpu"            # carte graphique Intel (Iris Xe) via OpenVINO
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.5
    tracker: str = "bytetrack.yaml"
    agnostic_nms: bool = Field(True, description="Filtre de doublons sans distinction de catégorie "
                               "(un camion ne peut pas être à la fois « truck » et « car »)")
    containment_thr: float = Field(0.8, ge=0, le=1, description="Supprime un véhicule dont le cadre est "
                                   "contenu à ce taux dans un cadre plus grand (0 = désactivé)")
    detect_traffic_lights: bool = True
    class_vote: Literal["area", "conf"] = Field(
        "area", description="Catégorie d'une piste : vote pondéré par confiance x surface du cadre "
        "(les vues proches, plus fiables, l'emportent) ; « conf » = ancien vote par confiance seule")
    riders: bool = Field(True, description="Compter comme moto une personne détectée sur la chaussée "
                         "qui se déplace vite (motard vu de dos que le modèle ne classe pas « moto »)")
    rider_min_speed_h: float = Field(1.2, gt=0, description="Vitesse minimale dans l'image, en hauteurs "
                                     "de cadre par seconde, pour qu'une personne soit un motard "
                                     "(piéton ~0,8 ; moto qui s'éloigne ~2)")
    # backend OpenCV
    min_area_px: int = 120
    bg_threshold: int = 28


class LaneCfg(_Strict):
    id: str
    polygon: List[Point]
    flow: List[Point] = Field(..., description="Deux points donnant le sens normal de circulation")
    speed_limit_kmh: float = 50.0
    stop_anomalous: bool = True
    stop_line: Optional[List[Point]] = None

    @field_validator("polygon")
    @classmethod
    def _p(cls, v):
        return _check_polygon(v)

    @field_validator("flow")
    @classmethod
    def _f(cls, v):
        return _check_segment(v)

    @field_validator("stop_line")
    @classmethod
    def _sl(cls, v):
        return None if v is None else _check_segment(v)


class LineCfg(_Strict):
    id: str
    points: List[Point]
    positive_label: str = "sens +"
    negative_label: str = "sens -"
    @field_validator("points")
    @classmethod
    def _s(cls, v):
        return _check_segment(v)


class ZoneCfg(_Strict):
    id: str
    polygon: List[Point]
    @field_validator("polygon")
    @classmethod
    def _p(cls, v):
        return _check_polygon(v)


class TrafficLightCfg(_Strict):
    id: str
    roi: Optional[Tuple[int, int, int, int]] = Field(None, description="x, y, w, h du feu")
    anchor: Optional[Point] = Field(None, description="Point proche du feu si détection YOLO")
    stop_line: List[Point]
    lanes: List[str] = []
    @field_validator("stop_line")
    @classmethod
    def _s(cls, v):
        return _check_segment(v)

    @model_validator(mode="after")
    def _need_locator(self):
        if self.roi is None and self.anchor is None:
            raise ValueError(f"feu {self.id} : indiquer 'roi' ou 'anchor'")
        return self


class SpeedingRule(_Strict):
    enabled: bool = True
    tolerance_kmh: float = 5.0
    min_duration_s: float = 1.0


class WrongWayRule(_Strict):
    enabled: bool = True
    min_distance_m: float = 8.0
    min_distance_px: float = 60.0
    min_duration_s: float = 0.8


class NoStoppingRule(_Strict):
    enabled: bool = True
    max_speed_kmh: float = 3.0
    max_speed_px_s: float = 4.0
    min_duration_s: float = 10.0


class RedLightRule(_Strict):
    enabled: bool = True
    min_red_s: float = 0.5


class StoppedVehicleRule(_Strict):
    enabled: bool = True
    max_speed_kmh: float = 3.0
    max_speed_px_s: float = 4.0
    min_duration_s: float = 30.0
    fluid_speed_kmh: float = 20.0


class CongestionRule(_Strict):
    enabled: bool = True
    max_speed_kmh: float = 15.0
    min_occupancy: float = 0.35
    min_duration_s: float = 60.0


class CameraMovedRule(_Strict):
    enabled: bool = True
    # Une vidéo locale ne peut pas être « déplacée » : un plan légèrement tremblé ou un poids lourd qui
    # remplit l'image y déclenchait de fausses alertes qui invalidaient les mesures. Règle appliquée aux
    # flux (caméras orientables) ; à activer pour un fichier avec on_files: true.
    on_files: bool = False
    max_shift_px: float = 12.0
    confirmations: int = 2
    check_every_s: float = 2.0
    max_spread_px: float = Field(8.0, description="Les décalages confirmés doivent concorder à cette valeur "
                                 "près : un véhicule qui passe donne des décalages incohérents")
    min_inlier_ratio: float = Field(0.5, description="Part des points concordants sous laquelle la mesure "
                                    "est jugée peu sûre et ignorée")


class DegradedRule(_Strict):
    enabled: bool = True
    frozen_s: float = 10.0
    black_level: float = 15.0
    saturated_level: float = 240.0


class RulesCfg(_Strict):
    speeding: SpeedingRule = SpeedingRule()
    wrong_way: WrongWayRule = WrongWayRule()
    no_stopping: NoStoppingRule = NoStoppingRule()
    red_light: RedLightRule = RedLightRule()
    stopped_vehicle: StoppedVehicleRule = StoppedVehicleRule()
    congestion: CongestionRule = CongestionRule()
    camera_moved: CameraMovedRule = CameraMovedRule()
    degraded: DegradedRule = DegradedRule()


class LevelsCfg(_Strict):
    dense: float = 0.15
    congested: float = 0.35
    smoothing: float = Field(0.2, gt=0, le=1, description="Coefficient du lissage exponentiel")


class EvidenceCfg(_Strict):
    enabled: bool = True
    pre_s: float = 5.0
    post_s: float = 5.0
    dir: str = "data/evidence"
    retention_days: int = 30
    codec: Literal["VP80", "mp4v"] = "VP80"
    max_width: int = 1280


class PlatesCfg(_Strict):
    enabled: bool = True
    min_vehicle_width_px: int = 120
    detector_model: str = "yolo-v9-t-384-license-plate-end2end"
    ocr_model: str = "global-plates-mobile-vit-v2-model"
    # Prudence : une lecture à 72 % s'est révélée fausse sur une plaque japonaise (essai du 08/12). Seuil
    # non calibré (2 images seulement) ; mieux vaut « illisible » qu'une plaque inventée.
    min_confidence: float = 0.8


class PublishCfg(_Strict):
    redis_url: Optional[str] = None
    jsonl_dir: str = "data/out"
    measures_every_s: float = 1.0
    snapshot_every_s: float = 10.0
    live_preview: bool = Field(True, description="Image annotée et floutée pour l'aperçu en direct (web)")
    live_fps: float = Field(5.0, gt=0, le=15)


class CameraConfig(_Strict):
    camera_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-]+$")
    name: str = ""
    source: SourceCfg
    analysis: AnalysisCfg = AnalysisCfg()
    detector: DetectorCfg = DetectorCfg()
    calibration_dir: str = "calibrations"
    lanes: List[LaneCfg] = []
    lines: List[LineCfg] = []
    no_stopping_zones: List[ZoneCfg] = []
    traffic_lights: List[TrafficLightCfg] = []
    rules: RulesCfg = RulesCfg()
    levels: LevelsCfg = LevelsCfg()
    evidence: EvidenceCfg = EvidenceCfg()
    plates: PlatesCfg = PlatesCfg()
    publish: PublishCfg = PublishCfg()
    debug: Dict[str, bool] = {}

    @model_validator(mode="after")
    def _cross_checks(self):
        ids = [x.id for x in self.lanes] + [x.id for x in self.lines] + \
              [x.id for x in self.no_stopping_zones] + [x.id for x in self.traffic_lights]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"identifiants en double : {sorted(dup)}")
        lane_ids = {x.id for x in self.lanes}
        for tl in self.traffic_lights:
            unknown = set(tl.lanes) - lane_ids
            if unknown:
                raise ValueError(f"feu {tl.id} : voies inconnues {sorted(unknown)}")
        if self.levels.dense >= self.levels.congested:
            raise ValueError("levels.dense doit être inférieur à levels.congested")
        return self

    @property
    def calibration_path(self) -> Path:
        return Path(self.calibration_dir) / self.camera_id


def apply_overrides(data: dict, overrides) -> dict:
    """Applique des réglages « chemin.pointé=valeur » (valeur lue en YAML), ex. ``source.target_fps=15``
    ou ``lines.0.points=[[0,1150],[700,1150]]``. Sert aux essais de variantes sans modifier la fiche."""
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"réglage invalide « {item} » (attendu : chemin=valeur)")
        value = yaml.safe_load(raw)
        parts = key.strip().split(".")
        node = data
        for p in parts[:-1]:
            node = node[int(p)] if isinstance(node, list) else node.setdefault(p, {})
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value
    return data


def load_camera_config(path: str | Path, overrides=None) -> CameraConfig:
    """Charge et valide une fiche caméra ; lève une erreur explicite dès le chargement."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data = apply_overrides(data, overrides)
    try:
        return CameraConfig.model_validate(data)
    except Exception as exc:  # message lisible pour l'administrateur
        raise ValueError(f"Fiche caméra invalide '{path}':\n{exc}") from exc


def dump_camera_config(cfg: CameraConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True,
                                         sort_keys=False), encoding="utf-8")
