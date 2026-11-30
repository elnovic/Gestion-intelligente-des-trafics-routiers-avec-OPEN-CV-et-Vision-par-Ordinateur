"""Manifeste du jeu de données réel : un clip par ligne, découpage PAR CAMÉRA.

``data/manifeste.csv`` (« ; », UTF-8) ::

    clip_id;camera_id;video;config;split;condition;meteo;date;heure;duree_s;camera_bougee;gt_counts;gt_speeds;gt_events;gt_mot;notes

* ``split`` : ``reglage`` (pour régler les seuils) ou ``test`` (pour mesurer, une seule fois).
* Une caméra n'apparaît que dans UN des deux ensembles : deux images de la même caméra
  se ressemblent trop, les mélanger gonflerait artificiellement les résultats.
* Chemins relatifs au dossier du manifeste ou absolus ; colonnes ``gt_*`` vides si la
  vérité terrain correspondante n'existe pas encore.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

COLUMNS = ["clip_id", "camera_id", "video", "config", "split", "condition", "meteo", "date", "heure",
           "duree_s", "camera_bougee", "gt_counts", "gt_speeds", "gt_events", "gt_mot", "notes"]
SPLITS = {"reglage", "test"}
CONDITIONS = {"jour", "pointe", "nuit", "pluie", "aube_crepuscule", "neige", "brouillard"}


@dataclass
class Clip:
    row: Dict[str, str]
    base: Path

    def __getattr__(self, k):
        if k in ("row", "base"):
            raise AttributeError(k)
        return self.row.get(k, "")

    def path(self, col: str) -> Optional[Path]:
        v = self.row.get(col, "").strip()
        if not v:
            return None
        p = Path(v)
        return p if p.is_absolute() else (self.base / p)


def read_manifest(path: str | Path) -> List[Clip]:
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    for i, r in enumerate(rows, start=2):
        if None in r:   # plus de valeurs que de colonnes
            raise ValueError(f"{path}, ligne {i} : {len(r[None])} valeur(s) de trop. Un « ; » se trouve "
                             f"probablement dans une cellule (ex. notes) : le remplacer par une virgule.")
        missing = [c for c in ("clip_id", "camera_id", "video", "config", "split") if c not in r]
        if missing:
            raise ValueError(f"{path} : colonnes manquantes dans l'en-tête : {', '.join(missing)}")
    return [Clip({k: (v or "").strip() for k, v in r.items()}, path.parent) for r in rows]


def write_manifest(path: str | Path, rows: List[Dict[str, str]]) -> None:
    with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter=";", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def check_manifest(clips: List[Clip]) -> List[str]:
    """Renvoie la liste des problèmes (vide = manifeste valide)."""
    errors: List[str] = []
    splits_by_cam: Dict[str, set] = defaultdict(set)
    ids = set()
    for c in clips:
        tag = c.clip_id or "?"
        if c.clip_id in ids:
            errors.append(f"{tag} : clip_id en double")
        ids.add(c.clip_id)
        if not c.camera_id:
            errors.append(f"{tag} : camera_id vide")
        if c.split not in SPLITS:
            errors.append(f"{tag} : split « {c.split} » (attendu : reglage ou test)")
        else:
            splits_by_cam[c.camera_id].add(c.split)
        if c.condition and c.condition not in CONDITIONS:
            errors.append(f"{tag} : condition « {c.condition} » inconnue ({', '.join(sorted(CONDITIONS))})")
        for col in ("video", "config"):
            p = c.path(col)
            if p is None:
                errors.append(f"{tag} : colonne {col} vide")
            elif not p.exists():
                errors.append(f"{tag} : fichier introuvable {p}")
        for col in ("gt_counts", "gt_speeds", "gt_events", "gt_mot"):
            p = c.path(col)
            if p is not None and not p.exists():
                errors.append(f"{tag} : {col} introuvable {p}")
    for cam, s in splits_by_cam.items():
        if len(s) > 1:
            errors.append(f"caméra {cam} présente dans reglage ET test : découpage par caméra violé")
    return errors


def summary(clips: List[Clip]) -> str:
    by = defaultdict(lambda: defaultdict(float))
    for c in clips:
        d = float(c.duree_s or 0)
        by[c.split][c.condition or "?"] += d
    lines = []
    for split in sorted(by):
        cams = sorted({c.camera_id for c in clips if c.split == split})
        lines.append(f"{split} : {len(cams)} caméra(s) {cams}")
        for cond, d in sorted(by[split].items()):
            lines.append(f"   {cond:<16} {d / 60:6.1f} min")
    gt = {col: sum(1 for c in clips if c.row.get(col)) for col in ("gt_counts", "gt_speeds", "gt_events", "gt_mot")}
    lines.append("vérités terrain : " + ", ".join(f"{k} {v}" for k, v in gt.items()))
    return "\n".join(lines)
