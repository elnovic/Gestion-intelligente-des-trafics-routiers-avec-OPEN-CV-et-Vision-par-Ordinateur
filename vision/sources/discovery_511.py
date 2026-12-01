"""Découverte des caméras des portails 511 américains.

Beaucoup de portails 511 (NY, GA, WI, AZ, ID, LA, AK...) partagent la même plateforme et
exposent une API JSON avec une clé développeur gratuite :
``https://<portail>/api/v2/get/cameras?key=<clé>&format=json`` (10 appels par minute au plus).

Caltrans (``--portal ca``) publie ses caméras en données ouvertes, sans clé, avec un champ
``streamingVideoURL`` (conditions d'utilisation : https://cwwp2.dot.ca.gov).

La clé n'est JAMAIS écrite dans le dépôt, dans une fiche ou dans un journal : elle est lue dans
la variable d'environnement ``TRAFIC_511_<PORTAIL>_KEY`` (ex. ``TRAFIC_511_GA_KEY``).

La liste reçue est gardée dans ``data/511/<portail>_cameras.json`` (sans la clé) pour être
parcourue sans rappeler l'API. Une caméra n'est utilisable par le système que si elle a un flux
VIDÉO (HLS .m3u8) : une simple image rafraîchie toutes les quelques secondes ne permet ni le
suivi ni le comptage.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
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
    "ca": "https://cwwp2.dot.ca.gov",          # Caltrans (Californie) : données ouvertes, sans clé
}
NO_KEY = {"ca"}
CALTRANS_DISTRICTS = range(1, 13)
CACHE_DIR = Path("data/511")
VIDEO_KEYS = ("VideoUrl", "VideoURL", "videoUrl", "StreamUrl", "StreamURL", "HlsUrl")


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
    direction: str = ""


def key_env(portal: str) -> str:
    return f"TRAFIC_511_{portal.upper()}_KEY"


def get_key(portal: str, key: Optional[str] = None) -> str:
    if portal in NO_KEY:
        return ""
    k = key or os.environ.get(key_env(portal), "").strip()
    if not k:
        raise RuntimeError(f"clé absente : définir la variable d'environnement {key_env(portal)} "
                           f"(setx {key_env(portal)} \"...\" puis rouvrir PowerShell)")
    return k


def _redact(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


def _get_json(url: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "trafic-vision/1.0 (recherche universitaire)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _find_video(d: Dict[str, Any]) -> Optional[str]:
    for k in VIDEO_KEYS:
        if d.get(k):
            return str(d[k])
    for v in d.values():                       # champ non documenté : toute adresse .m3u8
        if isinstance(v, str) and ".m3u8" in v.lower():
            return v
    return None


def parse_cameras(portal: str, payload: Iterable[Dict[str, Any]]) -> List[Camera511]:
    cams: List[Camera511] = []
    for item in payload:
        views = item.get("Views") or [item]          # format v2 : une caméra, plusieurs vues
        if isinstance(views, dict):
            views = [views]
        for i, v in enumerate(views):
            if item.get("Disabled") or item.get("Blocked") or str(v.get("Status", "")).lower() == "disabled":
                continue
            cams.append(Camera511(
                portal=portal,
                id=f"{item.get('Id', item.get('ID'))}" + (f"-{i}" if len(views) > 1 else ""),
                name=v.get("Description") or item.get("Name") or item.get("Location") or "",
                video_url=_find_video(v) or _find_video(item),
                image_url=v.get("Url") or item.get("Url"),
                lat=item.get("Latitude"), lon=item.get("Longitude"),
                roadway=item.get("Roadway") or item.get("RoadwayName") or "",
                direction=item.get("Direction") or "",
            ))
    return cams


def field_names(payload: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Noms des champs reçus (sans valeurs), pour vérifier le format réel de l'API."""
    top, views = set(), set()
    for item in payload[:200]:
        top |= set(item)
        for v in (item.get("Views") or []) if isinstance(item.get("Views"), list) else []:
            views |= set(v)
    return {"camera": sorted(top), "vue": sorted(views)}


def parse_caltrans(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Format CWWP2 de Caltrans (data > cctv > location / inService / imageData) -> format 511 v2."""
    out = []
    for rec in payload.get("data", []):
        c = rec.get("cctv", rec)
        loc, img = c.get("location", {}), c.get("imageData", {})
        if str(c.get("inService", "")).lower() != "true":
            continue
        vid = img.get("streamingVideoURL") or ""
        out.append({"Id": f"d{loc.get('district', '?')}-{c.get('index', '?')}",
                    "Name": loc.get("locationName") or loc.get("nearbyPlace") or "",
                    "Roadway": f"{loc.get('route', '')}{loc.get('routeSuffix', '') or ''}".strip(),
                    "Direction": loc.get("direction", ""), "Location": loc.get("nearbyPlace", ""),
                    "Latitude": _num(loc.get("latitude")), "Longitude": _num(loc.get("longitude")),
                    "Views": [{"Id": 0, "Status": "Enabled", "Description": img.get("imageDescription") or "",
                               "Url": (img.get("static") or {}).get("currentImageURL"),
                               "VideoUrl": vid if vid.lower().startswith("http") else None}]})
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fetch_caltrans() -> List[Dict[str, Any]]:
    base = KNOWN_PORTALS["ca"]
    out, errors = [], []
    for d in CALTRANS_DISTRICTS:
        url = f"{base}/data/d{d}/cctv/cctvStatusD{d:02d}.json"
        try:
            out += parse_caltrans(_get_json(url, timeout=30))
        except Exception as exc:
            errors.append(f"district {d} : {exc}")
    if not out:
        raise RuntimeError("Impossible de lire les listes Caltrans : " + " ; ".join(errors[:3]))
    return out


def fetch(portal: str, key: Optional[str] = None) -> List[Dict[str, Any]]:
    """Un appel à l'API (respecter 10 appels / minute). Le message d'erreur ne contient pas la clé."""
    if portal == "ca":
        return fetch_caltrans()
    k = get_key(portal, key)
    base = KNOWN_PORTALS.get(portal, portal).rstrip("/")
    q = urllib.parse.urlencode({"key": k, "format": "json"})
    last = ""
    for path in ("/api/v2/get/cameras", "/api/getcameras"):
        try:
            data = _get_json(f"{base}{path}?{q}")
            if isinstance(data, list):
                return data
            last = f"réponse inattendue ({type(data).__name__})"
        except Exception as exc:
            last = _redact(str(exc), k)
    raise RuntimeError(f"Impossible d'interroger {base} : {last}")


def refresh_cache(portal: str, key: Optional[str] = None, cache_dir: Path = CACHE_DIR) -> dict:
    payload = fetch(portal, key)
    cams = parse_cameras(portal, payload)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {"portal": portal, "fetched": time.time(), "fields": field_names(payload),
           "cameras": [asdict(c) for c in cams]}
    (cache_dir / f"{portal}_cameras.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def load_cache(portal: str, cache_dir: Path = CACHE_DIR) -> Optional[dict]:
    p = cache_dir / f"{portal}_cameras.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def search(cams: List[dict], text: str = "", only_video: bool = True) -> List[dict]:
    words = [w for w in re.split(r"\s+", text.lower()) if w]
    out = []
    for c in cams:
        if only_video and not c.get("video_url"):
            continue
        hay = f"{c['id']} {c['name']} {c.get('roadway', '')} {c.get('direction', '')}".lower()
        if all(w in hay for w in words):
            out.append(c)
    return out


def probe(url: str, timeout: float = 25.0) -> dict:
    """Le flux est-il lisible depuis ce PC ? (ffprobe : taille, cadence) — ne lit que l'en-tête."""
    cmd = ["ffprobe", "-v", "error", "-rw_timeout", str(int(timeout * 1e6)), "-select_streams", "v:0",
           "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate", "-of", "json", url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": "ffprobe introuvable" if isinstance(exc, FileNotFoundError) else "délai dépassé"}
    if r.returncode != 0:
        return {"ok": False, "error": (r.stderr.strip().splitlines() or ["erreur inconnue"])[-1][:200]}
    st = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]

    def fps(s):
        try:
            a, b = s.split("/")
            return round(float(a) / float(b), 2) if float(b) else None
        except (ValueError, AttributeError):
            return None
    return {"ok": bool(st.get("width")), "width": st.get("width"), "height": st.get("height"),
            "fps": fps(st.get("avg_frame_rate")) or fps(st.get("r_frame_rate"))}


def stub_id(cam: dict | Camera511) -> str:
    c = asdict(cam) if isinstance(cam, Camera511) else cam
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f"{c['portal']}{c['id']}".lower())


def write_camera_stub(cam: dict | Camera511, out_dir: str | Path, fps: Optional[float] = None) -> Path:
    """Fiche caméra minimale (sans la clé) ; zones et calibration à compléter (ou proposer)."""
    c = asdict(cam) if isinstance(cam, Camera511) else cam
    cid = stub_id(c)
    portal_name = KNOWN_PORTALS.get(c["portal"], c["portal"]).split("//")[-1]
    target = 6.0 if not fps else round(min(7.5, max(1.0, float(fps))), 2)
    data = {
        "camera_id": cid,
        "name": f"{c['name']} ({portal_name})"[:120],
        "source": {"uri": c["video_url"], "kind": "hls", "mode": "live", "target_fps": target, "loop": False},
        "analysis": {"width": 960},
        "detector": {"backend": "yolo", "model": "yolo26n.pt", "openvino": True, "device": "xpu"},
        "lanes": [], "lines": [], "no_stopping_zones": [], "traffic_lights": [],
    }
    header = (f"# Caméra {c['id']} du portail {portal_name} — {c.get('roadway', '')} {c.get('direction', '')}\n"
              f"# Position : {c.get('lat')}, {c.get('lon')} (pour la calibration : mesures sur Google Earth)\n"
              f"# Flux public analysé sans rediffusion ; données {portal_name}.\n")
    path = Path(out_dir) / f"{cid}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def discover(portal: str, key: Optional[str] = None, only_video: bool = True) -> List[Camera511]:
    """Compatibilité : appel direct de l'API, liste des caméras (avec flux vidéo par défaut)."""
    cams = parse_cameras(portal, fetch(portal, key))
    return [c for c in cams if c.video_url] if only_video else cams
