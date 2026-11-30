"""Outil interactif pour dessiner lignes et zones sur une image de la caméra.

  python tools/draw_zones.py --source <fichier|URL HLS|index webcam>

Clic gauche : ajouter un point   |  l : valider une LIGNE (2 points)
z : valider une ZONE (>= 3 points) |  u : annuler le dernier point
s : afficher le YAML à coller dans la config  |  q / Échap : quitter
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.sources import VideoSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--width", type=int, default=960, help="doit être égal à analysis_width")
    a = ap.parse_args()
    src = VideoSource("outil", a.source, target_fps=5, analysis_width=a.width)
    item = src.read()
    src.close()
    if item is None:
        sys.exit("Aucune image lue depuis la source")
    frame = item.image
    pts, lines, zones = [], [], []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])

    cv2.namedWindow("zones")
    cv2.setMouseCallback("zones", on_mouse)
    while True:
        img = frame.copy()
        for z in zones:
            cv2.polylines(img, [np.array(z["polygon"], np.int32)], True, (0, 255, 0), 2)
        for l in lines:
            cv2.line(img, tuple(l["p1"]), tuple(l["p2"]), (255, 0, 255), 2)
        for p in pts:
            cv2.circle(img, tuple(p), 4, (0, 255, 255), -1)
        cv2.imshow("zones", img)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("l") and len(pts) == 2:
            lines.append({"name": f"L{len(lines) + 1}", "p1": pts[0], "p2": pts[1]}); pts.clear()
        elif k == ord("z") and len(pts) >= 3:
            zones.append({"name": f"Z{len(zones) + 1}", "polygon": list(pts)}); pts.clear()
        elif k == ord("u") and pts:
            pts.pop()
        elif k == ord("s"):
            print(yaml.safe_dump({"lines": lines, "zones": zones}, default_flow_style=None,
                                 sort_keys=False))
        elif k in (27, ord("q")):
            break
    cv2.destroyAllWindows()
    print(yaml.safe_dump({"lines": lines, "zones": zones}, default_flow_style=None, sort_keys=False))


if __name__ == "__main__":
    main()
