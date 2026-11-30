"""Découverte des caméras des portails 511 américains (BF15, souhaitable).

Beaucoup de portails 511 (NY, GA, WI, AZ, ID, LA, AK...) partagent la même plateforme
et exposent une API JSON avec une clé développeur gratuite :

* ancienne forme : ``https://<portail>/api/getcameras?key=<clé>&format=json``
* forme v2       : ``https://<portail>/api/v2/get/cameras?key=<clé>&format=json``

Chaque caméra possède éventuellement un flux vidéo HLS (``VideoUrl``, en .m3u8).
Ce module interroge l'API, filtre les caméras qui ont un flux vidéo actif et peut
générer une fiche YAML de départ (zones et calibration restent à saisir).
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

KNOWN_PORTALS = {
    "ny": "https://511ny.org",
    "ga": "https://511ga.org",
    "wi": "https://511wi.gov",
    "az": "https://az511.com",
    "id": "https://511.idaho.gov",
    "la": "https://511la.org",
    "ak": "https://511.alaska.gov",
}


@dataclass
class Camera511:
    portal: str
    id: str
    name: str
    video_url: Optional[str]
    image_url: Optional[str]
    lat: Optional[float]
    lon: Optional[float]
    roadway: str = ""


def _get_json(url: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "trafic-vision/1.0 (recherche)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_cameras(portal: str, payload: Iterable[Dict[str, Any]]) -> List[Camera511]:
    cams: List[Camera511] = []
    for item in payload:
        views = item.get("Views") or [item]          # format v2 : une caméra, plusieurs vues
        for i, v in enumerate(views):
            if item.get("Disabled") or item.get("Blocked") or v.get("Status") == "Disabled":
                continue
            vid = v.get("VideoUrl") or item.get("VideoUrl")
            cams.append(Camera511(
                portal=portal,
                id=f"{item.get('Id', item.get('ID'))}" + (f"-{i}" if len(views) > 1 else ""),
                name=v.get("Description") or item.get("Name") or item.get("Location") or "",
                video_url=vid or None,
                image_url=v.get("Url") or item.get("Url"),
                lat=item.get("Latitude"), lon=item.get("Longitude"),
                roadway=item.get("Roadway") or item.get("RoadwayName") or "",
            ))
    return cams


def discover(portal: str, key: str, only_video: bool = True) -> List[Camera511]:
    base = KNOWN_PORTALS.get(portal, portal).rstrip("/")
    q = urllib.parse.urlencode({"key": key, "format": "json"})
    last_exc: Optional[Exception] = None
    for path in ("/api/v2/get/cameras", "/api/getcameras"):
        try:
            cams = parse_cameras(portal, _get_json(f"{base}{path}?{q}"))
            return [c for c in cams if c.video_url] if only_video else cams
        except Exception as exc:  # essaie l'autre forme de l'API
            last_exc = exc
    raise RuntimeError(f"Impossible d'interroger {base} : {last_exc}")


def write_camera_stub(cam: Camera511, out_dir: str | Path) -> Path:
    """Crée une fiche caméra minimale ; l'administrateur complète voies, lignes et calibration."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f"{cam.portal}_{cam.id}")
    data = {
        "camera_id": safe,
        "name": cam.name,
        "source": {"uri": cam.video_url, "kind": "hls", "mode": "live", "target_fps": 6},
        "detector": {"backend": "yolo", "model": "yolo26n.pt", "openvino": True, "device": "intel:gpu"},
        "lanes": [], "lines": [], "no_stopping_zones": [], "traffic_lights": [],
    }
    path = Path(out_dir) / f"{safe}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path
