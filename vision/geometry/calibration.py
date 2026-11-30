"""Calibration au sol : passage des pixels (image d'analyse) aux mètres par homographie.

Cas d'utilisation « Calibrer une caméra » :
  1. l'administrateur place ≥ 4 points au sol et saisit leurs coordonnées en mètres ;
  2. le système calcule l'homographie et l'erreur de reprojection ;
  3. contrôle d'une vue de dessus, validation ;
  4. enregistrement d'une nouvelle version, appliquée sans redémarrage.
Alternatives : points alignés -> refus (A1) ; erreur > 0,5 m -> avertissement (A2) ;
retour à la version précédente (A3).
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

MAX_ERROR_M = 0.5


class CalibrationError(ValueError):
    pass


def _tri_area(a, b, c) -> float:
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0


def _check_not_aligned(pts: np.ndarray, rel_tol: float, label: str) -> None:
    span = float(np.ptp(pts, axis=0).max()) or 1.0
    min_area = rel_tol * span * span
    # au moins un quadruplet sans trois points alignés
    for quad in itertools.combinations(range(len(pts)), 4):
        if all(_tri_area(*pts[list(tri)]) > min_area for tri in itertools.combinations(quad, 3)):
            return
    raise CalibrationError(f"points {label} alignés ou presque : calcul refusé")


@dataclass
class GroundCalibration:
    image_points: List[Tuple[float, float]]
    world_points: List[Tuple[float, float]]
    H: np.ndarray = field(repr=False, default=None)
    mean_error_m: float = 0.0
    max_error_m: float = 0.0
    version: int = 0
    created_at: float = field(default_factory=time.time)
    author: str = ""
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def compute(cls, image_points: Sequence[Sequence[float]], world_points: Sequence[Sequence[float]],
                author: str = "") -> "GroundCalibration":
        img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        wld = np.asarray(world_points, dtype=np.float64).reshape(-1, 2)
        if len(img) < 4 or len(img) != len(wld):
            raise CalibrationError("il faut au moins 4 points image et autant de points au sol")
        _check_not_aligned(img, 0.01, "image")
        _check_not_aligned(wld, 0.01, "au sol")
        H, _ = cv2.findHomography(img, wld, 0)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise CalibrationError("homographie dégénérée")
        cal = cls([tuple(map(float, p)) for p in img], [tuple(map(float, p)) for p in wld], H=H,
                  author=author)
        err = np.linalg.norm(cal.to_ground(img) - wld, axis=1)
        cal.mean_error_m, cal.max_error_m = float(err.mean()), float(err.max())
        if len(img) == 4:
            cal.warnings.append("4 points seulement : l'erreur de reprojection est nulle par "
                                "construction ; ajouter des points de contrôle pour la vérifier")
        if cal.mean_error_m > MAX_ERROR_M:
            cal.warnings.append(f"erreur moyenne {cal.mean_error_m:.2f} m > {MAX_ERROR_M} m")
        return cal

    # --------------------------------------------------------------- projection
    def to_ground(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def to_image(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, np.linalg.inv(self.H)).reshape(-1, 2)

    def birdseye(self, image: np.ndarray, px_per_m: float = 10.0,
                 margin_m: float = 2.0) -> np.ndarray:
        """Vue de dessus couvrant les points de calibration, pour le contrôle visuel."""
        w = np.asarray(self.world_points)
        x0, y0 = w.min(axis=0) - margin_m
        x1, y1 = w.max(axis=0) + margin_m
        S = np.array([[px_per_m, 0, -x0 * px_per_m], [0, -px_per_m, y1 * px_per_m], [0, 0, 1]])
        size = (int((x1 - x0) * px_per_m), int((y1 - y0) * px_per_m))
        size = (min(size[0], 2000), min(size[1], 2000))
        top = cv2.warpPerspective(image, S @ self.H, size)
        for p in w:
            q = (S @ np.array([p[0], p[1], 1.0]))[:2]
            cv2.circle(top, (int(q[0]), int(q[1])), 4, (0, 255, 255), -1)
        return top

    # --------------------------------------------------------------- stockage
    def to_dict(self) -> dict:
        return {"version": self.version, "created_at": self.created_at, "author": self.author,
                "image_points": [list(p) for p in self.image_points],
                "world_points": [list(p) for p in self.world_points],
                "H": self.H.tolist(), "mean_error_m": self.mean_error_m,
                "max_error_m": self.max_error_m, "warnings": self.warnings}

    @classmethod
    def from_dict(cls, d: dict) -> "GroundCalibration":
        return cls([tuple(p) for p in d["image_points"]], [tuple(p) for p in d["world_points"]],
                   H=np.asarray(d["H"], dtype=np.float64), mean_error_m=d.get("mean_error_m", 0.0),
                   max_error_m=d.get("max_error_m", 0.0), version=d.get("version", 0),
                   created_at=d.get("created_at", 0.0), author=d.get("author", ""),
                   warnings=d.get("warnings", []))


class CalibrationStore:
    """Versions successives d'une calibration : ``v001.yaml``, ``v002.yaml``... + ``active.json``."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)

    def versions(self) -> List[int]:
        if not self.dir.exists():
            return []
        return sorted(int(p.stem[1:]) for p in self.dir.glob("v*.yaml") if p.stem[1:].isdigit())

    def _path(self, v: int) -> Path:
        return self.dir / f"v{v:03d}.yaml"

    def save(self, cal: GroundCalibration, reference_image: Optional[np.ndarray] = None,
             activate: bool = True) -> int:
        self.dir.mkdir(parents=True, exist_ok=True)
        v = (self.versions() or [0])[-1] + 1
        cal.version = v
        self._path(v).write_text(yaml.safe_dump(cal.to_dict(), sort_keys=False), encoding="utf-8")
        if reference_image is not None:
            cv2.imwrite(str(self.dir / f"v{v:03d}_ref.jpg"), reference_image)
        if activate:
            self.activate(v)
        return v

    def activate(self, v: int) -> None:
        if v not in self.versions():
            raise CalibrationError(f"version {v} inconnue")
        (self.dir / "active.json").write_text(json.dumps({"version": v, "at": time.time()}))

    def active_version(self) -> Optional[int]:
        f = self.dir / "active.json"
        if f.exists():
            return int(json.loads(f.read_text())["version"])
        vs = self.versions()
        return vs[-1] if vs else None

    def rollback(self) -> int:
        cur = self.active_version()
        older = [v for v in self.versions() if cur is None or v < cur]
        if not older:
            raise CalibrationError("aucune version précédente")
        self.activate(older[-1])
        return older[-1]

    def load(self, v: Optional[int] = None) -> Optional[GroundCalibration]:
        v = self.active_version() if v is None else v
        if v is None or not self._path(v).exists():
            return None
        return GroundCalibration.from_dict(yaml.safe_load(self._path(v).read_text(encoding="utf-8")))

    def reference_image(self, v: Optional[int] = None) -> Optional[np.ndarray]:
        v = self.active_version() if v is None else v
        p = self.dir / f"v{v:03d}_ref.jpg" if v else None
        return cv2.imread(str(p)) if p and p.exists() else None

    def signature(self) -> Tuple[Optional[int], float]:
        """Change dès qu'une version est activée : sert au rechargement à chaud."""
        f = self.dir / "active.json"
        return (self.active_version(), f.stat().st_mtime if f.exists() else 0.0)
