"""Stabilisation d'une vidéo réelle filmée par une caméra qui bouge (à la main, vent, PTZ qui dérive).

Chaque image est recalée sur une image de référence par une homographie estimée sur des
points d'intérêt ORB (appariement + RANSAC : les véhicules en mouvement sont rejetés comme
points aberrants). Pour une caméra qui pivote sur elle-même, l'homographie est la
correction exacte ; si la caméra se déplace (translation), la correction n'est exacte que
pour le plan de la route, qui est justement le plan utile.

La stabilisation est une étape de PRÉTRAITEMENT : elle doit être mentionnée pour chaque
clip concerné (colonne ``notes`` du manifeste), et le journal produit (CSV) permet de
vérifier image par image la qualité du recalage.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def _features(gray: np.ndarray, orb):
    return orb.detectAndCompute(gray, None)


def stabilize(src: str, dst: str, width: int = 1080, ref_time: float = 0.0, max_frames: Optional[int] = None,
              min_inliers: int = 60, log_csv: Optional[str] = None) -> dict:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"vidéo illisible : {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    k = min(1.0, width / W0)
    size = (int(round(W0 * k)), int(round(H0 * k)))
    det_k = 720 / max(size)          # points d'intérêt calculés sur une image ≤ 720 px
    orb = cv2.ORB_create(4000, fastThreshold=10)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    ref_kp = ref_des = None
    frames = []
    idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if idx / fps >= ref_time:
            small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(cv2.resize(small, None, fx=det_k, fy=det_k, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            ref_kp, ref_des = _features(g, orb)
            break
        idx += 1
    if ref_des is None:
        raise SystemExit("image de référence introuvable")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    S = np.diag([det_k, det_k, 1.0])
    Sinv = np.linalg.inv(S)
    H_prev = np.eye(3)
    rows = []
    n = 0
    corners = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]]).reshape(-1, 1, 2)
    while True:
        ok, img = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(cv2.resize(small, None, fx=det_k, fy=det_k, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        kp, des = _features(g, orb)
        H, inl = None, 0
        if des is not None and len(kp) > 20:
            knn = matcher.knnMatch(des, ref_des, k=2)
            good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) >= min_inliers:
                a = np.float32([kp[m.queryIdx].pt for m in good])
                b = np.float32([ref_kp[m.trainIdx].pt for m in good])
                Hs, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                if Hs is not None:
                    inl = int(mask.sum())
                    if inl >= min_inliers:
                        H = Sinv @ Hs @ S          # homographie dans le repère de l'image de sortie
        status = "ok"
        if H is None:
            H, status = H_prev, "repris"           # recalage impossible : on garde le précédent
        H_prev = H
        out = cv2.warpPerspective(small, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        writer.write(out)
        shift = float(np.linalg.norm(cv2.perspectiveTransform(corners, H) - corners, axis=2).mean())
        rows.append({"image": n, "t_s": round(n / fps, 3), "points_retenus": inl, "correction_px": round(shift, 1),
                     "statut": status})
        n += 1
    cap.release()
    writer.release()
    if log_csv:
        with open(log_csv, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader()
            w.writerows(rows)
    corr = [r["correction_px"] for r in rows]
    return {"images": n, "fps": round(fps, 3), "taille_sortie": size,
            "correction_max_px": max(corr) if corr else 0.0,
            "images_reprises": sum(r["statut"] != "ok" for r in rows),
            "points_retenus_min": min(r["points_retenus"] for r in rows) if rows else 0}


def residual_motion(path: str, step: int = 15, mask_bottom_center: bool = False) -> list:
    """Mouvement résiduel (px) de chaque image par rapport à la première : contrôle de la stabilisation."""
    cap = cv2.VideoCapture(path)
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref = None
    out = []
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kp, des = orb.detectAndCompute(g, None)
            if ref is None:
                ref = (kp, des)
            else:
                m = bf.match(ref[1], des)
                a = np.float32([ref[0][x.queryIdx].pt for x in m])
                b = np.float32([kp[x.trainIdx].pt for x in m])
                M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC)
                out.append((i, float(np.hypot(M[0, 2], M[1, 2])) if M is not None else None))
        i += 1
    return out
