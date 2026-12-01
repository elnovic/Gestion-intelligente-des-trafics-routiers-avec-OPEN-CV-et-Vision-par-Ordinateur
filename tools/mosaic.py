"""Mosaïque : une image (milieu du premier clip) par caméra, pour trier les vues d'un coup d'œil.

    python tools\\mosaic.py [--clips data\\clips] [--out data\\mosaique.jpg]

Sous chaque vignette : identifiant de la caméra, nombre de clips, résolution.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/clips")
    ap.add_argument("--out", default="data/mosaique.jpg")
    ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args()
    tiles = []
    for d in sorted(p for p in Path(a.clips).iterdir() if p.is_dir()):
        vids = sorted(d.glob("*.mp4")) + sorted(d.glob("*.ts"))
        vids = [v for v in vids if "_stab" not in v.stem] or vids
        if not vids:
            continue
        cap = cv2.VideoCapture(str(vids[0]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, img = cap.read()
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not ok:
            continue
        img = cv2.resize(img, (400, int(400 * img.shape[0] / img.shape[1])))
        img = cv2.copyMakeBorder(img, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(img, f"{d.name}  {len(vids)} clips  {w}x{h}", (6, img.shape[0] - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    if not tiles:
        raise SystemExit(f"aucun clip dans {a.clips}")
    H = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"mosaïque : {a.out}")


if __name__ == "__main__":
    main()
