"""Chargement des vérités terrain RÉELLES produites par l'équipe.

Formats (CSV séparés par « ; », UTF-8, ouvrables dans Excel) :

* comptage manuel (``tools/annotate_counts.py``) ::

      # ligne=C1 t_debut=0.00 t_fin=600.00 annotateur=Reine
      t_s;direction;classe
      12.47;nord;car

* vitesses de référence (``tools/annotate_speed.py``) ::

      vehicule;t_a;t_b;distance_m;vitesse_kmh;incertitude_kmh;x_a;y_a
      1;31.533;32.867;36.58;98.8;4.9;512.0;400.5

* événements réels (saisis à la main en regardant la vidéo) ::

      type;t_debut;t_fin;zone;notes
      stopped_vehicle;145.0;210.0;L1;dépanneuse sur la voie de droite

* détection / suivi : export CVAT au format « MOT 1.1 » (dossier ou zip contenant
  ``gt/gt.txt`` et ``gt/labels.txt``).
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

LABEL_MAP = {
    "car": "car", "voiture": "car", "vehicle": "car", "van": "car", "pickup": "car",
    "motorcycle": "motorcycle", "moto": "motorcycle", "motorbike": "motorcycle",
    "bus": "bus", "truck": "truck", "camion": "truck", "lorry": "truck",
}
EVENT_TYPES = {"speeding", "wrong_way", "no_stopping", "red_light", "stopped_vehicle", "congestion",
               "camera_moved", "source_degraded"}


def _rows(path: Path) -> tuple[Dict[str, str], List[Dict[str, str]]]:
    meta: Dict[str, str] = {}
    lines = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#"):
            meta.update(dict(re.findall(r"(\w+)=([^\s]+)", line)))
        elif line.strip():
            lines.append(line)
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=";")
    return meta, [{k.strip(): (v or "").strip() for k, v in r.items()} for r in reader]


def _f(v: str) -> float:
    return float(v.replace(",", "."))


@dataclass
class CountsGT:
    line_id: str
    t_start: float
    t_end: float
    crossings: List[dict]
    annotator: str = ""


def load_counts(path: str | Path) -> CountsGT:
    meta, rows = _rows(Path(path))
    if "ligne" not in meta or "t_debut" not in meta or "t_fin" not in meta:
        raise ValueError(f"{path} : en-tête « # ligne=... t_debut=... t_fin=... » manquant")
    cr = []
    for r in rows:
        cls = LABEL_MAP.get(r["classe"].lower())
        if cls is None:
            raise ValueError(f"{path} : classe inconnue « {r['classe']} »")
        cr.append({"t": _f(r["t_s"]), "direction": r["direction"], "cls": cls})
    return CountsGT(meta["ligne"], _f(meta["t_debut"]), _f(meta["t_fin"]), cr, meta.get("annotateur", ""))


def load_speeds(path: str | Path) -> List[dict]:
    _, rows = _rows(Path(path))
    out = []
    for r in rows:
        out.append({"vehicle": r["vehicule"], "t_a": _f(r["t_a"]), "t_b": _f(r["t_b"]),
                    "distance_m": _f(r["distance_m"]), "speed_kmh": _f(r["vitesse_kmh"]),
                    "uncertainty_kmh": _f(r["incertitude_kmh"]), "xy": (_f(r["x_a"]), _f(r["y_a"]))})
    return out


def load_events(path: str | Path) -> List[dict]:
    _, rows = _rows(Path(path))
    out = []
    for r in rows:
        if r["type"] not in EVENT_TYPES:
            raise ValueError(f"{path} : type d'événement inconnu « {r['type']} »")
        t0, t1 = _f(r["t_debut"]), _f(r["t_fin"] or r["t_debut"])
        out.append({"type": r["type"], "t": t0, "t_end": t1, "zone": r.get("zone") or None,
                    "notes": r.get("notes", "")})
    return out


@dataclass
class MotGT:
    rows: List[dict] = field(default_factory=list)   # frame (0-based), id, cls, box (repère original)


def load_cvat_mot(path: str | Path) -> MotGT:
    """Lit un export CVAT « MOT 1.1 » : gt/gt.txt (frame,id,x,y,w,h,not_ignored,class_id,visibility)."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            gt = z.read(next(n for n in z.namelist() if n.endswith("gt/gt.txt"))).decode()
            names = [n for n in z.namelist() if n.endswith("labels.txt")]
            labels = z.read(names[0]).decode() if names else ""
    else:
        gt = (path / "gt" / "gt.txt").read_text()
        lab = path / "gt" / "labels.txt"
        labels = lab.read_text() if lab.exists() else ""
    label_list = [l.strip() for l in labels.splitlines() if l.strip()]
    out = MotGT()
    for line in gt.splitlines():
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        frame, tid = int(float(p[0])), int(float(p[1]))
        x, y, w, h = map(float, p[2:6])
        not_ignored = int(float(p[6])) if len(p) > 6 else 1
        cid = int(float(p[7])) if len(p) > 7 else 1
        name = label_list[cid - 1] if 0 < cid <= len(label_list) else "car"
        cls = LABEL_MAP.get(name.lower())
        if cls is None or not not_ignored:
            continue
        out.rows.append({"frame": frame - 1, "id": tid, "cls": cls, "box": [x, y, x + w, y + h]})
    return out
