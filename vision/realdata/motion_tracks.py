"""Pistes de secours par détection du MOUVEMENT (OpenCV pur, sans YOLO).

YOLO26n est entraîné sur des vues de côté : il suit mal les véhicules vus du dessus (drone) ou de
nuit. Le mouvement, lui, se voit quel que soit l'angle. On reconstitue le fond par la MÉDIANE de
toutes les images observées (un véhicule qui passe ne couvre un point de la route qu'une petite
partie du temps), on isole ce qui s'en écarte, et on relie les taches d'une image à l'autre. Le résultat a le même
format que les pistes de YOLO : ``propose()`` s'en sert sans changement.

Limites (à dire) :
* une caméra qui bouge (main, drone qui dérive) fait bouger tout le fond : il faut stabiliser d'abord ;
* un véhicule arrêté se fond dans le fond ; deux véhicules collés forment une seule tache ;
* ce ne sont pas des détections de véhicules : des piétons ou des feuilles peuvent s'ajouter,
  la proposition reste donc à vérifier.
"""
from __future__ import annotations

import time
from typing import Dict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..sources.video_source import resize_for_analysis


def motion_tracks(uri: str, width: int = 960, seconds: float = 30.0, target_fps: float = 8.0,
                  work_width: int = 480) -> Dict[int, np.ndarray]:
    """{id: tableau (t, x_milieu, y_bas, w, h)} en coordonnées de l'image d'analyse (``width`` px)."""
    cap = cv2.VideoCapture(int(uri) if uri.isdigit() else uri)
    if not cap.isOpened():
        raise ValueError("la vidéo ou le flux n'a pas pu être ouvert")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = fps if 1.0 <= fps <= 120.0 else 25.0
    step = max(1, int(round(fps / target_fps)))
    dt = step / fps
    n_target = int(seconds / dt)
    kc = int(0.04 * work_width) | 1                          # comble les petits trous dans une tache
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))
    # 1) lecture : images réduites gardées en mémoire (≈ 65 Mo pour 30 s)
    frames = []
    scale = 1.0
    t_start = time.monotonic()
    while len(frames) < n_target and time.monotonic() - t_start < seconds * 3 + 20:
        for _ in range(step - 1):
            cap.grab()
        ok, img = cap.read()
        if not ok:
            break
        full, _ = resize_for_analysis(img, width)
        scale = full.shape[1] / float(work_width)
        small = cv2.resize(full, (work_width, int(round(full.shape[0] / scale))), interpolation=cv2.INTER_AREA)
        frames.append(cv2.GaussianBlur(small, (5, 5), 0))
    cap.release()
    if len(frames) < 12:
        raise ValueError(f"seulement {len(frames)} image(s) lue(s) : le flux est trop lent ou trop court "
                         "pour repérer le mouvement")
    # 2a) caméra qui bouge ? décalage global entre images successives (corrélation de phase)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    h0, w0 = gray[0].shape
    blocks = [(r * h0 // 2, (r + 1) * h0 // 2, c * w0 // 3, (c + 1) * w0 // 3) for r in range(2) for c in range(3)]
    jumps = 0
    for g0, g1 in zip(gray, gray[1:]):
        # médiane des décalages par bloc : des véhicules qui roulent n'occupent que quelques blocs
        sh = [np.hypot(*cv2.phaseCorrelate(np.ascontiguousarray(g0[a:b, c:d]), np.ascontiguousarray(g1[a:b, c:d]))[0])
              for a, b, c, d in blocks]
        jumps += float(np.median(sh)) > 0.006 * work_width
    if jumps > 0.3 * (len(frames) - 1):
        raise ValueError("la caméra bouge (le décor entier se déplace d'une image à l'autre) : "
                         "stabiliser la vidéo d'abord, ou choisir un plan fixe")
    del gray
    # 2b) fond = médiane temporelle (une image sur deux suffit)
    bg = np.median(np.stack(frames[::2]), axis=0).astype(np.uint8)
    # 3) taches qui s'écartent du fond, puis suivi
    rows: Dict[int, list] = {}
    active: Dict[int, dict] = {}
    next_id, shaky = 1, 0
    for i, fr in enumerate(frames, 1):
        diff = cv2.absdiff(fr, bg).max(axis=2)
        fg = (diff > 28).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5)
        if (fg > 0).mean() > 0.25:                             # tout s'écarte du fond : la caméra bouge
            shaky += 1
            continue
        area_img = fg.shape[0] * fg.shape[1]
        n, _, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
        dets = [(float(cents[j][0]), float(cents[j][1]), float(stats[j, 2]), float(stats[j, 3]))
                for j in range(1, n) if 0.0003 * area_img <= stats[j, 4] <= 0.12 * area_img]
        ids = list(active)
        matched_d = set()
        if ids and dets:
            cost = np.zeros((len(ids), len(dets)))
            for a, tid in enumerate(ids):
                tr = active[tid]
                gap = i - tr["i"]
                px, py = tr["x"] + tr["vx"] * gap, tr["y"] + tr["vy"] * gap
                for b, d in enumerate(dets):
                    cost[a, b] = np.hypot(d[0] - px, d[1] - py)
            for a, b in zip(*linear_sum_assignment(cost)):
                tr, d = active[ids[a]], dets[b]
                gate = max(1.2 * max(tr["w"], tr["h"]), 14.0) + 2.0 * gap_speed(tr)
                if cost[a, b] <= gate:
                    gap = i - tr["i"]
                    tr.update(vx=(d[0] - tr["x"]) / gap, vy=(d[1] - tr["y"]) / gap, x=d[0], y=d[1],
                              w=d[2], h=d[3], i=i)
                    rows[ids[a]].append((i * dt, d[0] * scale, (d[1] + d[3] / 2) * scale, d[2] * scale, d[3] * scale))
                    matched_d.add(b)
        for b, d in enumerate(dets):
            if b not in matched_d:
                active[next_id] = {"x": d[0], "y": d[1], "w": d[2], "h": d[3], "vx": 0.0, "vy": 0.0, "i": i}
                rows[next_id] = [(i * dt, d[0] * scale, (d[1] + d[3] / 2) * scale, d[2] * scale, d[3] * scale)]
                next_id += 1
        for tid in [t for t, tr in active.items() if i - tr["i"] > 4]:
            del active[tid]
    i = len(frames)
    warm = 0
    if i and shaky > 0.3 * max(1, i - warm):
        raise ValueError("la caméra bouge (tout le fond change) : stabiliser la vidéo d'abord, "
                         "ou choisir un plan fixe")
    return {t: np.array(v) for t, v in rows.items() if len(v) >= 5}


def gap_speed(tr: dict) -> float:
    return float(np.hypot(tr["vx"], tr["vy"]))
