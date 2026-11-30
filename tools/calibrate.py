"""Calibration au sol d'une caméra à partir de marquages de longueur connue.

    python tools\\calibrate.py --config configs\\cameras\\ma_camera.yaml [--source clip.mp4]

1. Cliquer au moins 4 points AU SOL (coins de tirets, bords de voie) ; pour chacun, saisir
   ses coordonnées en mètres dans la console (X en travers de la route, Y le long).
2. Touche k puis clic : point de CONTRÔLE (non utilisé pour le calcul, sert à mesurer
   l'erreur réelle de la calibration). En prévoir au moins 2.
3. c : calculer (erreur aux points de calibration ET aux points de contrôle, vue de dessus).
4. s : enregistrer une nouvelle version (appliquée à chaud par le moteur).   u : annuler   q : quitter

Repères usuels aux États-Unis (MUTCD), À VÉRIFIER sur la caméra (outil de mesure de Google
Earth ou Google Maps) : tiret 10 ft = 3,05 m, intervalle 30 ft = 9,14 m (cycle 12,19 m),
largeur de voie autoroutière 12 ft = 3,66 m.
"""
import argparse

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from vision.config import load_camera_config
from vision.geometry.calibration import CalibrationError, CalibrationStore, GroundCalibration
from vision.realdata.player import first_frame, put_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--source")
    ap.add_argument("--at", type=float, default=2.0)
    a = ap.parse_args()
    cfg = load_camera_config(a.config)
    img0 = first_frame(a.source or cfg.source.uri, cfg.analysis.width, a.at)
    store = CalibrationStore(cfg.calibration_path)
    pts = []          # (x, y, X, Y, controle)
    state = {"control": False, "pending": None}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["pending"] = (float(x), float(y))

    cv2.namedWindow("calibration")
    cv2.setMouseCallback("calibration", on_mouse)
    cal = None
    while True:
        img = img0.copy()
        for i, (x, y, X, Y, ctl) in enumerate(pts):
            col = (255, 0, 255) if ctl else (0, 0, 255)
            cv2.circle(img, (int(x), int(y)), 5, col, -1)
            put_lines(img, [f"{i + 1}{'k' if ctl else ''} ({X:g};{Y:g})"], (int(x) + 6, int(y) - 6), col)
        put_lines(img, [f"{sum(not p[4] for p in pts)} pts calibration, {sum(p[4] for p in pts)} controle"
                        f"   k: prochain clic = controle ({'OUI' if state['control'] else 'non'})",
                        "c calculer  s enregistrer  u annuler  q quitter"], (8, img.shape[0] - 30))
        cv2.imshow("calibration", img)
        k = cv2.waitKey(30) & 0xFF
        if state["pending"]:
            x, y = state["pending"]
            state["pending"] = None
            cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)
            cv2.imshow("calibration", img)
            cv2.waitKey(1)
            raw = input(f"point ({x:.0f},{y:.0f}) : coordonnées au sol « X Y » en mètres (vide = annuler) : ")
            try:
                X, Y = (float(v.replace(",", ".")) for v in raw.split())
                pts.append((x, y, X, Y, state["control"]))
            except ValueError:
                print("point ignoré")
            state["control"] = False
        if k == ord("k"):
            state["control"] = True
        elif k == ord("u") and pts:
            pts.pop()
        elif k == ord("c"):
            calib = [p for p in pts if not p[4]]
            try:
                cal = GroundCalibration.compute([p[:2] for p in calib], [p[2:4] for p in calib], author="outil")
            except CalibrationError as exc:
                print("REFUS :", exc)
                cal = None
                continue
            print(f"erreur aux points de calibration : moyenne {cal.mean_error_m:.3f} m, max {cal.max_error_m:.3f} m")
            ctl = [p for p in pts if p[4]]
            if ctl:
                e = np.linalg.norm(cal.to_ground([p[:2] for p in ctl]) - np.array([p[2:4] for p in ctl]), axis=1)
                print(f"erreur aux points de CONTRÔLE : moyenne {e.mean():.3f} m, max {e.max():.3f} m "
                      f"({'OK' if e.mean() <= 0.5 else 'TROP ÉLEVÉE (> 0,5 m) : revoir les points'})")
                cal.warnings.append(f"contrôle : {len(ctl)} pts, erreur moyenne {e.mean():.3f} m")
            else:
                print("Aucun point de contrôle : l'erreur réelle n'est pas mesurée.")
            for w in cal.warnings:
                print("  -", w)
            cv2.imshow("vue de dessus (les voies doivent etre droites et paralleles)", cal.birdseye(img0, 10.0))
        elif k == ord("s"):
            if cal is None:
                print("calculer d'abord (c)")
                continue
            v = store.save(cal, reference_image=img0)
            print(f"version {v} enregistrée et activée dans {store.dir}")
        elif k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
