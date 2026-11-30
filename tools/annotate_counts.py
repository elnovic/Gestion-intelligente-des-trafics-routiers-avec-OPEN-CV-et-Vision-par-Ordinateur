"""Comptage MANUEL de référence sur une vidéo réelle (vérité terrain du comptage).

    python tools\\annotate_counts.py --config configs\\cameras\\ma_camera.yaml --video data\\clips\\cam\\clip.mp4
           --line C1 [--debut 0] [--fin 600] [--annotateur Reine]

La ligne de comptage de la fiche est affichée. Quand un véhicule la franchit (son point le
plus bas, sous la carrosserie, comme le moteur), appuyer sur :
   1 voiture   2 moto   3 bus   4 camion          -> sens + (libellé positive_label)
   7 voiture   8 moto   9 bus   0 camion          -> sens - (libellé negative_label)
   u annuler le dernier     espace lecture/pause   . / , image suivante / précédente   +/- vitesse
   q terminer et enregistrer
Conseil : compter à vitesse x0,5 ou image par image dans les moments chargés ; noter les
cas douteux (véhicule caché) dans le mémoire. Résultat : <video>_comptage.csv
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from vision.config import load_camera_config
from vision.realdata.player import KEYS_HELP, FramePlayer, put_lines, on_click, show

POS = {ord("1"): "car", ord("2"): "motorcycle", ord("3"): "bus", ord("4"): "truck"}
NEG = {ord("7"): "car", ord("8"): "motorcycle", ord("9"): "bus", ord("0"): "truck"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--line", default="C1")
    ap.add_argument("--debut", type=float, default=0.0)
    ap.add_argument("--fin", type=float, default=None)
    ap.add_argument("--annotateur", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_camera_config(a.config)
    line = next((l for l in cfg.lines if l.id == a.line), None)
    if line is None:
        raise SystemExit(f"ligne {a.line} absente de la fiche")
    pl = FramePlayer(a.video, cfg.analysis.width)
    pl.skip_seconds(a.debut)
    out = Path(a.out or Path(a.video).with_name(Path(a.video).stem + "_comptage.csv"))
    marks = []
    while True:
        idx, img = pl.frame
        view = img.copy()
        p = np.int32(line.points)
        cv2.line(view, tuple(p[0]), tuple(p[1]), (0, 255, 255), 2)
        npos = sum(1 for m in marks if m[1] == line.positive_label)
        put_lines(view, [f"t = {pl.t:7.2f} s  image {idx}  vitesse x{pl.speed:g}  {'LECTURE' if pl.playing else 'PAUSE'}",
                         f"+ {line.positive_label} : {npos}    - {line.negative_label} : {len(marks) - npos}",
                         "1-4 sens + (voiture moto bus camion)   7,8,9,0 sens -   u annuler", KEYS_HELP])
        if marks and pl.t - marks[-1][0] < 1.0:
            put_lines(view, [f"compté : {marks[-1][1]} {marks[-1][2]}"], (8, view.shape[0] - 12), (0, 255, 0))
        show("comptage", view)
        k = cv2.waitKey(pl.tick()) & 0xFF
        if k in POS:
            marks.append((pl.t, line.positive_label, POS[k]))
        elif k in NEG:
            marks.append((pl.t, line.negative_label, NEG[k]))
        elif k == ord("u") and marks:
            marks.pop()
        elif not pl.handle_key(k):
            break
        if pl.ended or (a.fin is not None and pl.t >= a.fin):
            pl.playing = False
            if pl.ended or a.fin is not None:
                print("fin de la plage : q pour enregistrer")
    fin = min(pl.t, a.fin) if a.fin is not None else pl.t
    with out.open("w", encoding="utf-8-sig") as fh:
        fh.write(f"# ligne={a.line} t_debut={a.debut:.2f} t_fin={fin:.2f} annotateur={a.annotateur or 'inconnu'}\n")
        fh.write("t_s;direction;classe\n")
        for t, d, c in sorted(marks):
            fh.write(f"{t:.3f};{d};{c}\n")
    print(f"{len(marks)} passage(s) enregistrés dans {out} (plage {a.debut:.1f}-{fin:.1f} s)")


if __name__ == "__main__":
    main()
