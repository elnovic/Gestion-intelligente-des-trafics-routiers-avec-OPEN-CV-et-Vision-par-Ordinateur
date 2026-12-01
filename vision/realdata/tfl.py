"""Collecte de clips réels sur les caméras routières de Londres (TfL JamCams, open data).

L'API publique ``https://api.tfl.gov.uk/Place/Type/JamCam`` liste environ 900 caméras ;
chacune expose un court extrait vidéo (≈ 10 s, 352×288, 25 img/s) renouvelé toutes les
quelques minutes sur ``https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk/<id>.mp4``.

Le collecteur télécharge, à intervalle régulier, l'extrait de chaque caméra choisie, ne
garde que les extraits NOUVEAUX (en-tête Last-Modified), les range comme les clips 511
(``data/clips/<camera_id>/``) et les ajoute au catalogue.

Licence : TfL Open Data (attribution « Powered by TfL Open Data »). Une clé gratuite
(``TFL_APP_KEY``, portail développeur TfL) n'est pas obligatoire mais relève les quotas.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .collect import append_catalog, probe

API = "https://api.tfl.gov.uk/Place/Type/JamCam"
ATTRIBUTION = "Powered by TfL Open Data"


@dataclass
class JamCam:
    id: str             # ex. JamCams_00001.07450
    name: str
    view: str
    lat: float
    lon: float
    video_url: Optional[str]
    available: bool

    @property
    def camera_id(self) -> str:
        return "tfl_" + self.id.replace("JamCams_", "").replace(".", "_")


def parse_jamcams(payload: List[dict]) -> List[JamCam]:
    cams = []
    for p in payload:
        props = {a.get("key"): a.get("value") for a in p.get("additionalProperties", [])}
        cams.append(JamCam(p.get("id", ""), p.get("commonName", ""), props.get("view", ""),
                           float(p.get("lat", 0.0)), float(p.get("lon", 0.0)), props.get("videoUrl"),
                           str(props.get("available", "true")).lower() == "true"))
    return cams


def _get(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": "trafic-vision/1.0 (projet academique)"})
    return urllib.request.urlopen(req, timeout=timeout)


def list_jamcams() -> List[JamCam]:
    url = API
    key = os.environ.get("TFL_APP_KEY")
    if key:
        url += "?" + urllib.parse.urlencode({"app_key": key})
    with _get(url) as r:
        return parse_jamcams(json.loads(r.read().decode("utf-8")))


def write_config_stub(cam: JamCam, out_dir: str | Path) -> Path:
    data = {
        "camera_id": cam.camera_id,
        "name": f"TfL JamCam {cam.name} ({cam.view}) — {ATTRIBUTION}",
        "source": {"uri": f"data/clips/{cam.camera_id}/", "kind": "file", "mode": "fast", "target_fps": 12.5},
        "analysis": {"width": 960},
        "detector": {"backend": "yolo", "model": "yolo26n.pt", "openvino": True, "device": "xpu", "imgsz": 640},
        "lanes": [], "lines": [], "no_stopping_zones": [], "traffic_lights": [],
    }
    path = Path(out_dir) / f"{cam.camera_id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(f"# {cam.name} — vue « {cam.view} » — lat {cam.lat}, lon {cam.lon}\n"
                        "# Extraits de 352x288 analysés à leur taille d'origine (pas d'agrandissement) :\n"
                        "# les coordonnées des voies et lignes sont en pixels de l'image 352x288.\n"
                        "# Tracer voies et ligne : python tools\\draw_zones.py --config <cette fiche> "
                        "--source <un clip>\n" + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
    return path


def fetch_once(cams: List[JamCam], out_dir: str | Path, seen: Dict[str, str]) -> List[Path]:
    """Télécharge l'extrait courant de chaque caméra s'il est nouveau ; renvoie les fichiers créés."""
    created, rows = [], []
    for cam in cams:
        if not cam.video_url:
            continue
        try:
            with _get(cam.video_url) as r:
                lm = r.headers.get("Last-Modified", "")
                if seen.get(cam.id) == lm:
                    continue
                data = r.read()
        except Exception as exc:
            print(f"  {cam.camera_id} : échec ({exc})")
            continue
        seen[cam.id] = lm
        stamp = parsedate_to_datetime(lm) if lm else datetime.now(timezone.utc)
        d = Path(out_dir) / cam.camera_id
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{cam.camera_id}_{stamp:%Y%m%d_%H%M%S}.mp4"
        if path.exists():
            continue
        path.write_bytes(data)
        info = probe(path)
        rows.append({"clip_id": path.stem, "camera_id": cam.camera_id, "video": str(path).replace("\\", "/"),
                     "date": f"{stamp:%Y-%m-%d}", "heure": f"{stamp:%H:%M} UTC", **info,
                     "source": cam.video_url, "notes": f"{cam.name} ({cam.view}) ; {ATTRIBUTION}"})
        created.append(path)
    if rows:
        append_catalog(Path(out_dir) / "catalogue.csv", rows)
    return created


def collect(camera_ids: List[str], every_s: float = 300, rounds: int = 12, out_dir: str = "data/clips",
            config_dir: Optional[str] = "configs/cameras") -> List[Path]:
    allc = {c.id: c for c in list_jamcams()}
    wanted = []
    for cid in camera_ids:
        key = cid if cid.startswith("JamCams_") else f"JamCams_{cid}"
        if key not in allc:
            hint = ""
            if not re.fullmatch(r"\d{5}\.\d{5}", key.replace("JamCams_", "")):
                hint = (" — format attendu 00001.07450 ; sous PowerShell, mettre la liste ENTRE GUILLEMETS "
                        "(sinon 00001.07450 devient le nombre 1.0745)")
            print(f"caméra inconnue : {cid}{hint}")
            continue
        wanted.append(allc[key])
        if config_dir:
            write_config_stub(allc[key], config_dir)
    seen: Dict[str, str] = {}
    out: List[Path] = []
    for i in range(rounds):
        t0 = time.monotonic()
        new = fetch_once(wanted, out_dir, seen)
        out += new
        print(f"[{i + 1}/{rounds}] {datetime.now():%H:%M:%S} : {len(new)} nouvel(s) extrait(s) "
              f"(total {len(out)})", flush=True)
        if i + 1 < rounds:
            time.sleep(max(0.0, every_s - (time.monotonic() - t0)))
    return out
