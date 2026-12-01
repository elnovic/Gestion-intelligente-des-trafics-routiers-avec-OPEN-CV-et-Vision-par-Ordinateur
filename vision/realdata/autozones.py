"""Proposition automatique des zones à partir des trajectoires réellement observées.

Le moteur tourne quelques dizaines de secondes sur la vidéo (ou le flux), sans zones. Les pistes
des véhicules en mouvement donnent :

* l'axe de la route (moyenne des directions, angle doublé : un sens et l'autre comptent pareil) ;
* la ligne de comptage, perpendiculaire à l'axe, à l'endroit traversé par le plus de pistes et
  où les véhicules sont les plus grands (bien séparés) ;
* le nom des deux sens (« approche » si le cadre grandit, « eloignement » s'il rétrécit) ;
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


def propose(tracks: Dict[int, np.ndarray], width: int, height: int) -> dict:
    mv = _moving(tracks)
    if len(mv) < MIN_TRACKS:
        raise ValueError(f"seulement {len(mv)} véhicule(s) en mouvement suivi(s) : il en faut au moins "
                         f"{MIN_TRACKS}. Analyser plus longtemps ou choisir un passage plus chargé.")
    # ---- axe de la route
    th, wt = [], []
    for a in mv.values():
        d = a[-1, 1:3] - a[0, 1:3]
        th.append(np.arctan2(d[1], d[0]))
        wt.append(np.hypot(*d))
    th, wt = np.array(th), np.array(wt)
    phi = 0.5 * np.arctan2((wt * np.sin(2 * th)).sum(), (wt * np.cos(2 * th)).sum())
    u = np.array([np.cos(phi), np.sin(phi)])
    if abs(u[0]) <= np.tan(np.radians(35)) * abs(u[1]):
        # route vue de face (à moins de 35° de la verticale) : les lignes perpendiculaires au sol
        # sont parallèles à l'horizon, donc horizontales dans l'image, même pour les voies latérales
        u = np.array([0.0, 1.0])
    elif abs(u[1]) >= abs(u[0]):
        u = u if u[1] >= 0 else -u            # route « verticale » : u descend dans l'image
    else:
        u = u if u[0] >= 0 else -u            # route « horizontale » : u va vers la droite
    v = np.array([-u[1], u[0]])

    def A(p):
        return p @ u

    def B(p):
        return p @ v

    pts = np.vstack([a[:, 1:3] for a in mv.values()])
    hs = np.concatenate([a[:, 4] for a in mv.values()])
    ws = np.concatenate([a[:, 3] for a in mv.values()])
    pa = A(pts)
    span = {k: (A(a[:, 1:3]).min(), A(a[:, 1:3]).max()) for k, a in mv.items()}
    # ---- position de la ligne : couverture maximale, puis véhicules les plus grands
    cands = np.linspace(np.percentile(pa, 10), np.percentile(pa, 90), 41)
    band = max(np.median(hs), 10)
    cov = np.array([sum(lo <= c <= hi for lo, hi in span.values()) for c in cands])
    size = np.array([np.median(hs[np.abs(pa - c) < band]) if (np.abs(pa - c) < band).any() else 0
                     for c in cands])
    # pas trop près du bord de l'image : les véhicules y sont coupés
    lim = np.array([max(abs(u[0]) * width, abs(u[1]) * height)])[0]
    inside = (cands >= 0.12 * lim) & (cands <= 0.85 * lim) if u[0] >= 0 and u[1] >= 0 else np.ones_like(cands, bool)
    cov = np.where(inside, cov, 0)
    ok = cov >= 0.85 * cov.max()
    a_star = float(cands[ok][np.argmax(size[ok])])
    near = np.abs(pa - a_star) < 2 * band
    pb = B(pts[near])
    margin = 0.6 * float(np.median(ws[near]))
    b_lo, b_hi = np.percentile(pb, 3) - margin, np.percentile(pb, 97) + margin
    p1, p2 = a_star * u + b_lo * v, a_star * u + b_hi * v
    p1 = np.clip(p1, [0, 0], [width - 1, height - 1])
    p2 = np.clip(p2, [0, 0], [width - 1, height - 1])
    if p1[0] > p2[0] or (p1[0] == p2[0] and p1[1] > p2[1]):
        p1, p2 = p2, p1
    seg = p2 - p1
    n_plus = np.array([-seg[1], seg[0]])      # côté « + » du compteur
    # ---- les deux sens
    groups: Dict[int, List[int]] = {1: [], -1: []}
    for k, a in mv.items():
        groups[1 if (a[-1, 1:3] - a[0, 1:3]) @ u >= 0 else -1].append(k)
    for s in (1, -1):                         # un « sens » de moins de 15 % des pistes : bruit
        if len(groups[s]) < 0.15 * len(mv):
            groups[s] = []
    growth = {s: float(np.median([_growth(mv[k]) for k in ks])) if ks else 0.0 for s, ks in groups.items()}
    names = {}
    if abs(u[1]) >= abs(u[0]) or (growth[1] * growth[-1] < 0):
        for s in (1, -1):
            g = growth[s] if groups[s] else -growth[-s]
            names[s] = "approche" if g > 0 else "eloignement"
        if names[1] == names[-1]:             # perspective trompeuse : on se fie au sens de l'image
            names = {1: "descendant", -1: "montant"} if abs(u[1]) >= abs(u[0]) else \
                {1: "vers la droite", -1: "vers la gauche"}
    else:
        names = {1: "vers la droite", -1: "vers la gauche"}
    s_plus = 1 if u @ n_plus > 0 else -1
    line = {"id": "C1", "points": [[int(round(p1[0])), int(round(p1[1]))], [int(round(p2[0])), int(round(p2[1]))]],
            "positive_label": names[s_plus], "negative_label": names[-s_plus]}
    # ---- voies : regroupement latéral par sens
    lanes, lane_stats = [], []
    for s, ks in groups.items():
        if len(ks) < 3:
            continue
        b_at = []
        for k in ks:
            a = mv[k]
            i = int(np.argmin(np.abs(A(a[:, 1:3]) - a_star)))
            b_at.append(B(a[i, 1:3]))
        order = np.argsort(b_at)
        b_sorted = np.array(b_at)[order]
        wmed = float(np.median([np.median(mv[k][:, 3]) for k in ks]))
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
        lane_polys = _lane_polygons(clusters, mv, A, B, u, v)
        for c, poly in zip(clusters, lane_polys):
            if poly is None:
                continue
            left, right, centers = poly
            flow = centers if s == 1 else centers[::-1]
            lanes.append({"polygon": [[int(round(x)), int(round(y))] for x, y in left + right[::-1]],
                          "flow": [[int(round(flow[0][0])), int(round(flow[0][1]))],
                                   [int(round(flow[-1][0])), int(round(flow[-1][1]))]],
                          "speed_limit_kmh": 50.0, "stop_anomalous": True})
            lane_stats.append({"sens": names[s], "pistes": len(c)})
    for i, ln in enumerate(lanes, 1):
        ln["id"] = f"L{i}"
        lane_stats[i - 1]["id"] = ln["id"]
    lanes = [{"id": l["id"], **{k: v for k, v in l.items() if k != "id"}} for l in lanes]
    for ln in lanes:                          # bornage à l'image
        ln["polygon"] = [[min(max(x, 0), width - 1), min(max(y, 0), height - 1)] for x, y in ln["polygon"]]
    return {"lanes": lanes, "lines": [line], "no_stopping_zones": [], "traffic_lights": [],
            "stats": {"pistes_en_mouvement": len(mv), "pistes_par_sens": {names[s]: len(k) for s, k in groups.items() if k},
                      "voies": lane_stats}}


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


def run_autozones(config_path: str, seconds: float = 30.0, out: Optional[str] = None) -> dict:
    """Fait tourner le moteur sans zones pendant ``seconds`` puis écrit la proposition (JSON)."""
    import tempfile

    from ..config import load_camera_config
    from ..worker import CameraWorker
    cfg = load_camera_config(config_path)
    is_file = not cfg.source.uri.startswith(("http", "rtsp")) and not cfg.source.uri.isdigit()
    data = cfg.model_dump()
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
    prop = propose(tracks, wdt, h)
    prop["stats"]["secondes_analysees"] = seconds
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prop, ensure_ascii=False, indent=1), encoding="utf-8")
    st = prop["stats"]
    print(f"Proposition écrite : {out}\n  {st['pistes_en_mouvement']} véhicules en mouvement ; "
          f"sens : {st['pistes_par_sens']} ; {len(prop['lanes'])} voie(s) ; ligne C1 "
          f"{prop['lines'][0]['points']} (+ = {prop['lines'][0]['positive_label']})", flush=True)
    print("À VÉRIFIER dans l'éditeur de zones avant d'enregistrer.", flush=True)
    return prop
