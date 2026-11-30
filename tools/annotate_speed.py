"""Vitesses de RÉFÉRENCE par chronométrage entre deux repères au sol de distance connue.

    python tools\\annotate_speed.py --video data\\clips\\cam\\clip.mp4 --distance 36.58 [--width 960]

1. Au démarrage : cliquer 2 points pour le repère A (ex. début d'un tiret), puis 2 points
   pour le repère B (début du tiret situé N cycles plus loin). --distance = écart réel A-B
   en mètres (ex. 3 cycles de 12,19 m = 36,58 m ; à vérifier sur Google Earth).
2. Pour chaque véhicule : avancer image par image ( . et , ). Sur l'image où l'AVANT du
   véhicule touche A, cliquer sur le véhicule ; puis sur l'image où il touche B, cliquer à
   nouveau. u annule le dernier clic, q enregistre.

Incertitude : chaque instant est connu à ±1 image près ; l'incertitude de la référence
(colonne incertitude_kmh) vaut v × (1/fps) / durée. Plus le trajet A-B est long, plus la
référence est précise : viser une durée ≥ 1 s (incertitude ≤ ~7 % à 15 images/s).
Résultat : <video>_vitesses.csv
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from vision.realdata.player import KEYS_HELP, FramePlayer, put_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--distance", type=float, required=True, help="distance réelle entre A et B (m)")
    ap.add_argument("--width", type=int, default=960, help="analysis.width de la fiche caméra")
    ap.add_argument("--debut", type=float, default=0.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    pl = FramePlayer(a.video, a.width)
    pl.skip_seconds(a.debut)
    out = Path(a.out or Path(a.video).with_name(Path(a.video).stem + "_vitesses.csv"))
    refs, clicks, rows = [], [], []
    pending = None          # (t_a, x, y)

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            clicks.append((float(x), float(y)))

    cv2.namedWindow("vitesse")
    cv2.setMouseCallback("vitesse", on_mouse)
    while True:
        idx, img = pl.frame
        view = img.copy()
        for i in range(0, len(refs) - 1, 2):
            cv2.line(view, tuple(np.int32(refs[i])), tuple(np.int32(refs[i + 1])), (0, 255, 255), 2)
            put_lines(view, ["AB"[i // 2]], tuple(np.int32(refs[i])), (0, 255, 255))
        for p in refs[len(refs) - len(refs) % 2:]:
            cv2.circle(view, tuple(np.int32(p)), 4, (0, 255, 255), -1)
        while clicks:
            x, y = clicks.pop(0)
            if len(refs) < 4:
                refs.append((x, y))
            elif pending is None:
                pending = (pl.t, x, y)
            else:
                t_a, xa, ya = pending
                dt = pl.t - t_a
                if dt <= 0:
                    print("B doit être après A")
                    continue
                v = a.distance / dt * 3.6
                unc = v * (1.0 / pl.fps) / dt
                rows.append((len(rows) + 1, t_a, pl.t, v, unc, xa, ya))
                print(f"véhicule {len(rows)} : {v:.1f} km/h ± {unc:.1f}")
                pending = None
        if pending:
            cv2.circle(view, (int(pending[1]), int(pending[2])), 6, (0, 0, 255), 2)
        msg = ("cliquer 2 points pour le repère A puis 2 pour B" if len(refs) < 4 else
               ("cliquer le véhicule quand son avant touche A" if pending is None else
                "avancer jusqu'à B et cliquer le véhicule"))
        put_lines(view, [f"t = {pl.t:7.3f} s  image {idx}  {pl.fps:g} img/s  {len(rows)} véhicule(s)", msg,
                         "u annuler   " + KEYS_HELP])
        cv2.imshow("vitesse", view)
        k = cv2.waitKey(pl.tick()) & 0xFF
        if k == ord("u"):
            if pending:
                pending = None
            elif rows:
                rows.pop()
        elif not pl.handle_key(k):
            break
    with out.open("w", encoding="utf-8-sig") as fh:
        fh.write(f"# distance_m={a.distance} fps={pl.fps:g} largeur_analyse={a.width}\n")
        fh.write("vehicule;t_a;t_b;distance_m;vitesse_kmh;incertitude_kmh;x_a;y_a\n")
        for n, ta, tb, v, u, x, y in rows:
            fh.write(f"{n};{ta:.3f};{tb:.3f};{a.distance};{v:.2f};{u:.2f};{x:.1f};{y:.1f}\n")
    print(f"{len(rows)} référence(s) enregistrée(s) dans {out}")


if __name__ == "__main__":
    main()
