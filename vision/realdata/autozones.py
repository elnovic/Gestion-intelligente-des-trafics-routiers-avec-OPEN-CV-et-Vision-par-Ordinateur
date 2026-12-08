"""Proposition automatique des zones à partir des trajectoires réellement observées.

Le moteur tourne quelques dizaines de secondes sur la vidéo (ou le flux), sans zones. Les pistes
des véhicules en mouvement donnent :

* l'axe de la route (moyenne des directions, angle doublé : un sens et l'autre comptent pareil) ;
* une ligne de comptage PAR SENS observé (chaque chaussée a la sienne), perpendiculaire à ce
  sens, à l'endroit traversé par le plus de pistes et où les véhicules sont les plus grands ;
  côté « + » = le sens observé (« approche » si le cadre grandit, « eloignement » s'il rétrécit),
  côté « − » = « contresens » ;
* une voie par regroupement des positions latérales des pistes d'un même sens, avec la flèche
  du sens observé.

Ce n'est qu'une PROPOSITION : elle doit être vérifiée et enregistrée dans l'éditeur. Rien
d'automatique pour la calibration (il faut des distances réelles), les zones d'arrêt interdit
(c'est une règle de circulation, pas une observation) ni la ligne d'arrêt des feux.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

MIN_TRACKS = 6


def load_mot(path: str | Path) -> Dict[int, np.ndarray]:
    """tracks_mot.txt -> {id: tableau (t, x_bas, y_bas, w, h)} trié par t (classe ignorée)."""
    rows = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split(",")
        if len(f) < 7 or f[2] in ("", "None", "-1"):
            continue
        t, tid, x, y, w, h = float(f[1]), int(float(f[2])), *map(float, f[3:7])
        rows[tid].append((t, x + w / 2, y + h, w, h))
    return {k: np.array(sorted(v)) for k, v in rows.items()}


def _moving(tracks: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    """Pistes d'au moins 1 s, qui avancent franchement et en ligne à peu près droite
    (écarte les objets immobiles, la végétation qui bouge et les pistes qui sautent)."""
    out = {}
    for k, a in tracks.items():
        if len(a) < 5 or a[-1, 0] - a[0, 0] < 1.0:
            continue
        disp = np.hypot(a[-1, 1] - a[0, 1], a[-1, 2] - a[0, 2])
        path = np.hypot(np.diff(a[:, 1]), np.diff(a[:, 2])).sum()
        if disp >= max(1.5 * np.median(a[:, 4]), 20) and disp >= 0.7 * path:
            out[k] = a
    return out


def _growth(a: np.ndarray) -> float:
    """Pente de log(hauteur du cadre) par seconde : > 0 le véhicule se rapproche."""
    t, lh = a[:, 0], np.log(np.maximum(a[:, 4], 1))
    if np.ptp(t) <= 0:
        return 0.0
    return float(np.polyfit(t, lh, 1)[0])


def _axis(arrs) -> np.ndarray:
    """Direction moyenne des pistes (angle doublé : un sens et l'autre comptent pareil)."""
    th, wt = [], []
    for a in arrs:
        d = a[-1, 1:3] - a[0, 1:3]
        th.append(np.arctan2(d[1], d[0]))
        wt.append(np.hypot(*d))
    th, wt = np.array(th), np.array(wt)
    phi = 0.5 * np.arctan2((wt * np.sin(2 * th)).sum(), (wt * np.cos(2 * th)).sum())
    return np.array([np.cos(phi), np.sin(phi)])


def _overlap(a1, a2, b1, b2, tol: float) -> float:
    """Part des points du segment a1-a2 situés à moins de ``tol`` px du segment b1-b2."""
    d = b2 - b1
    L2 = float(d @ d) or 1.0
    pts = a1 + np.linspace(0, 1, 21)[:, None] * (a2 - a1)
    t = np.clip(((pts - b1) @ d) / L2, 0, 1)
    dist = np.linalg.norm(pts - (b1 + t[:, None] * d), axis=1)
    return float((dist < tol).mean())


def _image_dir(u) -> str:
    if abs(u[1]) >= abs(u[0]):
        return "vers le bas" if u[1] > 0 else "vers le haut"
    return "vers la droite" if u[0] > 0 else "vers la gauche"


def propose(tracks: Dict[int, np.ndarray], width: int, height: int) -> dict:
    """Une ligne de comptage et des voies PAR SENS de circulation observé."""
    mv = _moving(tracks)
    if len(mv) < MIN_TRACKS:
        raise ValueError(f"seulement {len(mv)} véhicule(s) en mouvement suivi(s) : il en faut au moins "
                         f"{MIN_TRACKS}. Analyser plus longtemps ou choisir un passage plus chargé.")
    u0 = _axis(mv.values())
    groups: Dict[int, List[int]] = {1: [], -1: []}
    for k, a in mv.items():
        groups[1 if (a[-1, 1:3] - a[0, 1:3]) @ u0 >= 0 else -1].append(k)
    groups = {s: ks for s, ks in groups.items() if len(ks) >= max(3, 0.15 * len(mv))}
    if not groups:
        raise ValueError("aucun sens de circulation net : trajectoires trop désordonnées")
    growth = {s: float(np.median([_growth(mv[k]) for k in ks])) for s, ks in groups.items()}
    names = {s: ("approche" if g > 0 else "eloignement") for s, g in growth.items()}
    axes = {}
    for s, ks in groups.items():
        ug = _axis([mv[k] for k in ks])
        mean_d = np.mean([mv[k][-1, 1:3] - mv[k][0, 1:3] for k in ks], axis=0)
        ug = ug if ug @ mean_d >= 0 else -ug                  # orienté dans le sens de circulation
        if abs(ug[0]) <= np.tan(np.radians(35)) * abs(ug[1]):
            # route vue de face : les lignes perpendiculaires au sol sont horizontales dans l'image
            ug = np.array([0.0, np.sign(ug[1]) or 1.0])
        axes[s] = ug
    if len(set(names.values())) < len(names):                  # perspective trompeuse
        names = {s: _image_dir(axes[s]) for s in groups}

    lines, lanes, lane_stats, dropped = [], [], [], []
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]], float)
    for s in sorted(groups, key=lambda s: -len(groups[s])):
        ks, u = groups[s], axes[s]
        v = np.array([-u[1], u[0]])
        A = lambda p, u=u: p @ u          # noqa: E731
        B = lambda p, v=v: p @ v          # noqa: E731
        arrs = [mv[k] for k in ks]
        pts = np.vstack([a[:, 1:3] for a in arrs])
        hs = np.concatenate([a[:, 4] for a in arrs])
        ws = np.concatenate([a[:, 3] for a in arrs])
        pa = A(pts)
        span = [(A(a[:, 1:3]).min(), A(a[:, 1:3]).max()) for a in arrs]
        cands = np.linspace(np.percentile(pa, 10), np.percentile(pa, 90), 41)
        band = max(float(np.median(hs)), 10.0)
        ca = A(corners)
        lo_i, hi_i = ca.min() + 0.10 * np.ptp(ca), ca.min() + 0.88 * np.ptp(ca)   # loin des bords
        cov = np.array([sum(lo <= c <= hi for lo, hi in span) if lo_i <= c <= hi_i else 0 for c in cands])
        if cov.max() == 0:
            cov = np.array([sum(lo <= c <= hi for lo, hi in span) for c in cands])
        size = np.array([np.median(hs[np.abs(pa - c) < band]) if (np.abs(pa - c) < band).any() else 0
                         for c in cands])
        ok = cov >= 0.85 * cov.max()
        a_star = float(cands[ok][np.argmax(size[ok])])
        near = np.abs(pa - a_star) < 2 * band
        pb = B(pts[near])
        margin = 0.6 * float(np.median(ws[near]))
        p1 = a_star * u + (np.percentile(pb, 3) - margin) * v
        p2 = a_star * u + (np.percentile(pb, 97) + margin) * v
        p1 = np.clip(p1, [0, 0], [width - 1, height - 1])
        p2 = np.clip(p2, [0, 0], [width - 1, height - 1])
        if p1[0] > p2[0] or (p1[0] == p2[0] and p1[1] > p2[1]):
            p1, p2 = p2, p1
        seg = p2 - p1
        n_plus = np.array([-seg[1], seg[0]])
        pos, neg = (names[s], "contresens") if u @ n_plus > 0 else ("contresens", names[s])
        if any(_overlap(p1, p2, np.array(l["points"][0], float), np.array(l["points"][1], float), band) > 0.5
               for l in lines):
            # cette ligne recouvre celle d'un sens plus fréquent : mêmes véhicules comptés deux fois
            # -> sens écarté (souvent des pistes parasites)
            dropped.append(f"{names[s]} ({len(ks)} pistes, recouvre la ligne d'un sens plus fréquent)")
            continue
        lines.append({"id": f"C{len(lines) + 1}",
                      "points": [[int(round(p1[0])), int(round(p1[1]))], [int(round(p2[0])), int(round(p2[1]))]],
                      "positive_label": pos, "negative_label": neg})
        # voies de ce sens : regroupement des positions latérales au niveau de la ligne
        b_at = []
        for a in arrs:
            i = int(np.argmin(np.abs(A(a[:, 1:3]) - a_star)))
            b_at.append(B(a[i, 1:3]))
        order = np.argsort(b_at)
        b_sorted = np.array(b_at)[order]
        wmed = float(np.median([np.median(a[:, 3]) for a in arrs]))
        clusters, cur = [], [order[0]]
        for i in range(1, len(order)):
            if b_sorted[i] - b_sorted[i - 1] > 0.5 * wmed:
                clusters.append(cur)
                cur = []
            cur.append(order[i])
        clusters.append(cur)
        clusters = [[ks[i] for i in c] for c in clusters if len(c) >= max(3, 0.08 * len(ks))]
        if not clusters:
            continue
        for c, poly in zip(clusters, _lane_polygons(clusters, mv, A, B, u, v)):
            if poly is None:
                continue
            left, right, centers = poly
            lanes.append({"polygon": [[int(round(x)), int(round(y))] for x, y in left + right[::-1]],
                          "flow": [[int(round(centers[0][0])), int(round(centers[0][1]))],
                                   [int(round(centers[-1][0])), int(round(centers[-1][1]))]],
                          "speed_limit_kmh": 50.0, "stop_anomalous": True})
            lane_stats.append({"sens": names[s], "pistes": len(c)})
    out_lanes = []
    for i, ln in enumerate(lanes, 1):
        lane_stats[i - 1]["id"] = f"L{i}"
        ln["polygon"] = [[min(max(x, 0), width - 1), min(max(y, 0), height - 1)] for x, y in ln["polygon"]]
        out_lanes.append({"id": f"L{i}", **ln})
    return {"lanes": out_lanes, "lines": lines, "no_stopping_zones": [], "traffic_lights": [],
            "stats": {"pistes_en_mouvement": len(mv),
                      "pistes_par_sens": {names[s]: len(k) for s, k in groups.items()},
                      "voies": lane_stats, "sens_ecartes": dropped}}


def default_proposal(width: int, height: int) -> dict:
    """Dernier recours : une ligne horizontale au milieu bas de l'image. Ce n'est PAS une observation :
    la personne doit la déplacer sur la route."""
    y = int(round(0.6 * height))
    return {"lanes": [], "lines": [{"id": "C1", "points": [[int(0.1 * width), y], [int(0.9 * width), y]],
                                    "positive_label": "vers le bas", "negative_label": "vers le haut"}],
            "no_stopping_zones": [], "traffic_lights": [],
            "stats": {"pistes_en_mouvement": 0, "pistes_par_sens": {}, "voies": [], "sens_ecartes": []}}


def propose_with_fallbacks(tracks, uri: str, width: int, height: int, analysis_width: int,
                           seconds: float = 30.0) -> dict:
    """1) pistes de YOLO ; 2) sinon pistes par mouvement ; 3) sinon ligne par défaut. Le champ
    ``stats.methode`` dit laquelle a servi, et ``stats.raisons`` pourquoi les précédentes ont échoué."""
    reasons = []
    try:
        prop = propose(tracks, width, height)
        prop["stats"].update(methode="yolo", raisons=reasons)
        return prop
    except ValueError as exc:
        reasons.append(f"YOLO : {exc}")
    try:
        from .motion_tracks import motion_tracks
        mt = motion_tracks(uri, analysis_width, seconds)
        prop = propose(mt, width, height)
        prop["stats"].update(methode="mouvement", raisons=reasons)
        return prop
    except ValueError as exc:
        reasons.append(f"Mouvement : {exc}")
    prop = default_proposal(width, height)
    prop["stats"].update(methode="defaut", raisons=reasons)
    return prop


def _lane_polygons(clusters, mv, A, B, u, v, n_slices: int = 6):
    """Pour chaque groupe de pistes : bords gauche/droit et centres, tranche par tranche le long de
    la route. Entre deux voies voisines, la limite est le milieu de leurs centres."""
    data = []
    for c in clusters:
        P = np.vstack([mv[k][:, 1:5] for k in c])         # x, y, w, h
        data.append((A(P[:, :2]), B(P[:, :2]), P[:, 2], P[:, 3]))
    a_all = np.concatenate([d[0] for d in data])
    lo, hi = np.percentile(a_all, 5), np.percentile(a_all, 95)
    edges = np.linspace(lo, hi, n_slices + 1)
    per = [dict() for _ in clusters]                      # tranche -> (centre b, demi-largeur)
    for si in range(n_slices):
        mid = []
        for ci, (pa, pb, w, h) in enumerate(data):
            m = (pa >= edges[si]) & (pa <= edges[si + 1])
            if m.sum() >= 2:
                half = 0.5 * float(np.median(np.abs(v[0]) * w[m] + np.abs(v[1]) * h[m]))
                mid.append((float(np.median(pb[m])), half, ci))
        mid.sort()
        for j, (cb, half, ci) in enumerate(mid):
            left = cb - half if j == 0 else max(cb - half, (mid[j - 1][0] + cb) / 2)
            right = cb + half if j == len(mid) - 1 else min(cb + half, (mid[j + 1][0] + cb) / 2)
            per[ci][si] = (left, right, cb, (edges[si] + edges[si + 1]) / 2)
    out = []
    for ci in range(len(clusters)):
        sl = [per[ci][k] for k in sorted(per[ci])]
        if len(sl) < 2:
            out.append(None)
            continue
        def xy(a, b):
            p = a * u + b * v
            return (float(p[0]), float(p[1]))
        left = [xy(a, l) for l, r, cb, a in sl]
        right = [xy(a, r) for l, r, cb, a in sl]
        centers = [xy(a, cb) for l, r, cb, a in sl]
        out.append((left, right, centers))
    return out


def record_probe_clip(uri: str, seconds: float, out_dir: str) -> tuple:
    """Enregistre ``seconds`` secondes d'un flux dans un fichier (ffmpeg, sans ré-encodage) pour l'analyser
    ensuite à pleine vitesse. Renvoie (chemin, durée_obtenue_s, secondes_écoulées). Lève SystemExit avec un
    message clair si le flux ne répond pas ou arrive trop lentement."""
    import subprocess
    import time
    from .collect import ffmpeg_exe, probe
    out = Path(out_dir) / "clip.ts"
    out.unlink(missing_ok=True)            # jamais le clip d'un essai précédent
    out.with_suffix(".mp4").unlink(missing_ok=True)
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-rw_timeout", "15000000", "-i", uri,
           "-t", str(int(seconds)), "-c", "copy", "-map", "0:v:0", "-y", str(out)]
    t0 = time.monotonic()
    err = ""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds * 2 + 40)
        err = r.stderr
    except subprocess.TimeoutExpired:
        err = "délai dépassé"
    spent = time.monotonic() - t0
    if not out.exists() or out.stat().st_size < 50_000:
        raise SystemExit("le flux ne répond pas (" + ((err.strip().splitlines() or ["aucune donnée reçue"])[-1][:140])
                         + "). Caméra hors service ou connexion trop lente : choisir une autre caméra.")
    mp4 = out.with_suffix(".mp4")
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(out), "-c", "copy",
                        str(mp4)], capture_output=True)
    path = mp4 if r.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0 else out
    got = probe(path).get("duree_s", 0.0)
    if got < 8:
        raise SystemExit(f"seulement {got:.0f} s de flux reçus en {spent:.0f} s : la connexion est trop lente "
                         "pour cette caméra. Choisir une autre caméra ou une vidéo locale.")
    return path, got, spent


def run_autozones(config_path: str, seconds: float = 30.0, out: Optional[str] = None) -> dict:
    """Fait tourner le moteur sans zones pendant ``seconds`` puis écrit la proposition (JSON)."""
    import tempfile

    from ..config import load_camera_config
    from ..worker import CameraWorker
    cfg = load_camera_config(config_path)
    is_file = not cfg.source.uri.startswith(("http", "rtsp")) and not cfg.source.uri.isdigit()
    data = cfg.model_dump()
    clip_dir = tempfile.TemporaryDirectory()
    src_uri = cfg.source.uri
    if cfg.source.uri.startswith(("http", "rtsp")):
        # Un flux ne donne qu'une image par seconde ou moins sur une connexion lente : attendre 180 images
        # prendrait des minutes. On enregistre d'abord un clip (ffmpeg), puis on l'analyse à pleine vitesse.
        print(f"Enregistrement de {seconds:.0f} s du flux...", flush=True)
        clip, got, spent = record_probe_clip(cfg.source.uri, seconds, clip_dir.name)
        print(f"Clip de {got:.0f} s reçu en {spent:.0f} s (débit x{got / max(spent, 0.1):.1f} du temps réel).", flush=True)
        src_uri = str(clip)
        data["source"].update(uri=src_uri, kind="file")
        is_file = True
        seconds = min(seconds, got)
    for k in ("lanes", "lines", "no_stopping_zones", "traffic_lights"):
        data[k] = []
    data["source"]["loop"] = False
    if is_file:
        data["source"]["mode"] = "fast"
    data["rules"]["camera_moved"]["enabled"] = False
    from ..config import CameraConfig
    cfg2 = CameraConfig.model_validate(data)
    out = Path(out or f"data/out/{cfg.camera_id}/zones_proposees.json")
    with tempfile.TemporaryDirectory() as tmp:
        w = CameraWorker(cfg2, eval_dir=tmp)
        print(f"Analyse de {seconds:.0f} s de vidéo pour repérer les trajectoires...", flush=True)
        w.run(max_frames=int(seconds * cfg.source.target_fps))
        tracks = load_mot(Path(tmp) / "tracks_mot.txt")
        shape = getattr(w, "_shape", None)
    if shape is None:
        raise SystemExit("aucune image lue : vérifier la source de la fiche")
    h, wdt = shape[:2]
    prop = propose_with_fallbacks(tracks, src_uri, wdt, h, cfg.analysis.width, seconds)
    clip_dir.cleanup()
    prop["stats"]["secondes_analysees"] = seconds
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prop, ensure_ascii=False, indent=1), encoding="utf-8")
    st = prop["stats"]
    print(f"Méthode : {st['methode']}" + ("".join(f"\n  - {r}" for r in st["raisons"]) if st["raisons"] else ""), flush=True)
    print(f"Proposition écrite : {out}\n  {st['pistes_en_mouvement']} véhicules en mouvement ; "
          f"sens : {st['pistes_par_sens']} ; {len(prop['lanes'])} voie(s) ; lignes : "
          + " ; ".join(f"{l['id']} {l['points']} (+ = {l['positive_label']})" for l in prop["lines"]), flush=True)
    print("À VÉRIFIER dans l'éditeur de zones avant d'enregistrer.", flush=True)
    return prop
