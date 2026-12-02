"""Collecte de clips réels sur les flux publics (acteur « Planificateur »).

ffmpeg copie le flux HLS sans réencodage (``-c copy`` : aucun coût de calcul), un appel
(donc une session HLS neuve) par clip. Chaque segment terminé est ajouté au catalogue
``data/clips/catalogue.csv`` ; les colonnes ``meteo`` et ``camera_bougee`` sont à
compléter à la main en regardant le clip.

Prérequis Windows : ``winget install Gyan.FFmpeg`` (puis rouvrir PowerShell).
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

CATALOG_COLS = ["clip_id", "camera_id", "video", "date", "heure", "duree_s", "largeur", "hauteur", "fps",
                "meteo", "camera_bougee", "source", "notes"]


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg introuvable : `winget install Gyan.FFmpeg`, puis rouvrir PowerShell")
    return exe


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if n <= 0 or fps <= 0:            # .ts : le nombre d'images n'est pas toujours connu, on compte
        n = 0
        while cap.grab():
            n += 1
        fps = fps or 15.0
    cap.release()
    return {"duree_s": round(n / fps, 1) if fps else 0, "largeur": int(w), "hauteur": int(h), "fps": round(fps, 2)}


def append_catalog(catalog: Path, rows) -> None:
    new = not catalog.exists()
    catalog.parent.mkdir(parents=True, exist_ok=True)
    with catalog.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CATALOG_COLS, delimiter=";", extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def record(uri: str, camera_id: str, out_dir: str = "data/clips", duration_s: float = 3600,
           segment_s: int = 600, remux_mp4: bool = True, notes: str = "") -> list:
    """Enregistre ``duration_s`` secondes du flux en segments ; renvoie les chemins créés."""
    cam_dir = Path(out_dir) / camera_id
    cam_dir.mkdir(parents=True, exist_ok=True)
    before = set(cam_dir.glob("*.ts"))
    # Un appel ffmpeg PAR clip : chaque clip ouvre une nouvelle session HLS. Certains serveurs
    # (Caltrans/Wowza) refusent (403) les segments d'une session trop longue ; une session courte
    # par clip évite ce blocage sans multiplier les connexions simultanées.
    n = max(1, int(round(duration_s / segment_s)))
    for k in range(n):
        for attempt in range(3):
            out = cam_dir / f"{camera_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ts"
            cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-rw_timeout", "15000000",
                   "-i", uri, "-t", str(int(segment_s)), "-c", "copy", "-map", "0:v:0", "-y", str(out)]
            print(f"clip {k + 1}/{n} ({segment_s} s)" + (f", essai {attempt + 1}" if attempt else "") + " ...",
                  flush=True)
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=segment_s + 90)
                err = r.stderr
            except subprocess.TimeoutExpired:
                err = "délai dépassé"
            forbidden = err.count("403")
            if out.exists() and out.stat().st_size > 100_000 and forbidden < 5:
                break
            msg = "accès refusé (403) par le serveur" if forbidden else (err.strip().splitlines() or ["?"])[-1][:160]
            print(f"  échec : {msg} ; nouvelle session dans 20 s", flush=True)
            if out.exists() and out.stat().st_size <= 100_000:
                out.unlink()
            time.sleep(20)
    created = sorted(set(cam_dir.glob("*.ts")) - before)
    rows, paths = [], []
    for ts in created:
        path = ts
        if remux_mp4:     # .mp4 : lecture et retour arrière fiables dans OpenCV et CVAT
            mp4 = ts.with_suffix(".mp4")
            r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(ts),
                                "-c", "copy", "-movflags", "+faststart", str(mp4)])
            if r.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0:
                ts.unlink()
                path = mp4
        info = probe(path)
        if info["duree_s"] < 5:
            continue
        stamp = datetime.strptime(path.stem.rsplit("_", 2)[-2] + path.stem.rsplit("_", 1)[-1], "%Y%m%d%H%M%S")
        rows.append({"clip_id": path.stem, "camera_id": camera_id, "video": str(path).replace("\\", "/"),
                     "date": stamp.strftime("%Y-%m-%d"), "heure": stamp.strftime("%H:%M"), **info,
                     "source": uri, "notes": notes})
        paths.append(path)
    append_catalog(Path(out_dir) / "catalogue.csv", rows)
    print(f"{len(rows)} clip(s) ajouté(s) à {Path(out_dir) / 'catalogue.csv'}")
    return paths


def record_schedule(uri: str, camera_id: str, every_s: float, count: int, **kw) -> None:
    for i in range(count):
        t0 = time.monotonic()
        record(uri, camera_id, **kw)
        if i + 1 < count:
            time.sleep(max(0.0, every_s - (time.monotonic() - t0)))


def resolve_511(portal: str, key: Optional[str], camera_id_511: str) -> Optional[str]:
    """Retrouve l'URL actuelle d'une caméra (les URL des flux 511 changent parfois)."""
    from ..sources.discovery_511 import discover
    for c in discover(portal, key):
        if c.id == camera_id_511:
            return c.video_url
    return None
