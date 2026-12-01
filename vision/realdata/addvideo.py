"""Ajout d'une vidéo locale (Pexels, Pixabay, vidéo filmée par l'équipe) au jeu de données.

Étapes :
1. contrôle de la cadence : les smartphones enregistrent souvent à cadence VARIABLE ; le
   moteur date chaque image par numéro / fps, ce qui fausserait les vitesses. Si la cadence
   varie, la vidéo est réencodée à cadence fixe (FFmpeg) ;
2. rangement dans ``data/clips/<camera_id>/`` et inscription au catalogue ;
3. fiche caméra de départ (voies et lignes à tracer ensuite) ;
4. stabilisation (optionnelle) : à faire si la caméra bouge (vidéo filmée à la main).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Optional

import yaml

from .collect import append_catalog, probe


def slug(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()   # é -> e
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_").lower()
    return s[:48] or "video"


def frame_rates(path: str | Path) -> Optional[dict]:
    """Cadences nominale et moyenne (ffprobe) ; None si ffprobe est absent."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    r = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(path)],
                       capture_output=True, text=True)
    try:
        st = json.loads(r.stdout)["streams"][0]
        rf = float(Fraction(st["r_frame_rate"]))
        af = float(Fraction(st["avg_frame_rate"])) if st.get("avg_frame_rate", "0/0") != "0/0" else rf
        return {"nominal": rf, "average": af}
    except Exception:
        return None


def is_variable(rates: Optional[dict], tol: float = 0.01) -> bool:
    if not rates or rates["average"] <= 0:
        return False
    return abs(rates["nominal"] - rates["average"]) / rates["average"] > tol


def to_constant_fps(src: Path, dst: Path, fps: float) -> None:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("cadence variable détectée mais ffmpeg est absent : winget install Gyan.FFmpeg")
    subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an",
                    "-vf", f"fps={fps:.3f}", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", str(dst)], check=True)


def write_config(camera_id: str, name: str, video: Path, out_dir: str | Path, target_fps: float) -> Path:
    path = Path(out_dir) / f"{camera_id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data.setdefault("source", {})["uri"] = str(video).replace("\\", "/")
    else:
        data = {
            "camera_id": camera_id, "name": name,
            "source": {"uri": str(video).replace("\\", "/"), "kind": "file", "mode": "fast",
                       "target_fps": target_fps},
            "analysis": {"width": 960},
            "detector": {"backend": "yolo", "model": "yolo26n.pt", "openvino": True, "device": "xpu",
                         "imgsz": 640},
            "lanes": [], "lines": [], "no_stopping_zones": [], "traffic_lights": [],
            "evidence": {"dir": "data/evidence", "pre_s": 5, "post_s": 5},
            "publish": {"jsonl_dir": "data/out"},
        }
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def add_video(src: str | Path, name: str, camera_id: Optional[str] = None, out_dir: str = "data/clips",
              config_dir: str = "configs/cameras", source_note: str = "", move: bool = False,
              target_fps: float = 7.5) -> dict:
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(src)
    cid = slug(camera_id or name)
    d = Path(out_dir) / cid
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    dst = d / f"{cid}_{stamp:%Y%m%d_%H%M%S}.mp4"
    rates = frame_rates(src)
    converted = False
    if is_variable(rates):
        to_constant_fps(src, dst, round(rates["average"]))
        converted = True
        if move:
            src.unlink()
    elif move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))
    info = probe(dst)
    note = f"{source_note} ; " if source_note else ""
    if converted:
        note += f"cadence variable ({rates['nominal']:.2f} nominale / {rates['average']:.2f} moyenne) convertie en fixe"
    append_catalog(Path(out_dir) / "catalogue.csv", [{
        "clip_id": dst.stem, "camera_id": cid, "video": str(dst).replace("\\", "/"),
        "date": f"{stamp:%Y-%m-%d}", "heure": f"{stamp:%H:%M}", **info, "source": src.name, "notes": note}])
    cfg = write_config(cid, name, dst, config_dir, min(target_fps, info.get("fps") or target_fps))
    return {"camera_id": cid, "video": str(dst), "config": str(cfg), "converted": converted,
            "rates": rates, **info}
