"""Ce que le modèle voit vraiment, image par image, SANS suivi ni filtre ni vote.

    python tools\\voir_detections.py --video <clip>.mp4 --t 21.6 22.0 22.4 [--model yolo26n.pt] [--imgsz 640]

Pour chaque instant : l'image d'analyse (960 px de large) avec TOUS les cadres des classes
personne / voiture / moto / bus / camion dès une confiance de 5 %, chacun avec sa classe et sa
confiance. Sert à comprendre un oubli ou une erreur de catégorie avant de changer un réglage :
- rien autour du véhicule        -> le modèle ne le voit pas (essayer un modèle plus grand) ;
- un cadre mais confiance < 25 %  -> il est filtré par le seuil ``detector.conf`` ;
- un cadre « person » sur un motard -> l'option ``detector.riders`` peut le compter comme moto ;
- « car » sur l'arrière d'un camion -> le vote pondéré par la surface (``class_vote: area``) doit
  donner « truck » si les vues proches sont justes.
Résultat : data/diagnostic/<clip>_<t>.jpg et une planche data/diagnostic/<clip>_planche.jpg.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from vision.detection.yolo_tracker import openvino_dir
from vision.sources.video_source import resize_for_analysis

NAMES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COLORS = {0: (200, 200, 200), 2: (235, 160, 60), 3: (0, 140, 255), 5: (210, 90, 200), 7: (0, 220, 255)}


def frame_at(path: str, t: float, width: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Pas d'image à {t} s dans {path}")
    return resize_for_analysis(img, width)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t", type=float, nargs="+", required=True, help="instants en secondes")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=960, help="largeur de l'image d'analyse")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="xpu", help="xpu (carte graphique Intel) ou cpu")
    ap.add_argument("--out", default="data/diagnostic")
    a = ap.parse_args()
    from ultralytics import YOLO
    ov = openvino_dir(a.model, a.imgsz)
    model = YOLO(str(ov), task="detect") if ov.exists() else YOLO(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for t in a.t:
        img = frame_at(a.video, t, a.width)
        r = model.predict(img, imgsz=a.imgsz, conf=a.conf, classes=list(NAMES), device=a.device,
                          verbose=False)[0]
        vis = img.copy()
        lines = []
        for box, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                             r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            col = COLORS.get(c, (0, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2 if p >= 0.25 else 1)
            txt = f"{NAMES.get(c, c)} {p:.2f}"
            cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            lines.append(f"  {NAMES.get(c, c):<10} {p:.2f}  cadre {x1},{y1} -> {x2},{y2}  ({x2 - x1}x{y2 - y1} px)")
        cv2.putText(vis, f"t = {t:.2f} s   (trait fin : confiance < 0,25)", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        p = out / f"{Path(a.video).stem}_{t:.2f}.jpg"
        cv2.imwrite(str(p), vis)
        print(f"t = {t:.2f} s : {len(lines)} cadre(s) -> {p}")
        print("\n".join(sorted(lines, key=lambda s: -float(s.split()[1]))))
        tiles.append(vis)
    h = min(x.shape[0] for x in tiles)
    sheet = np.hstack([cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)) for x in tiles])
    if sheet.shape[1] > 2400:
        sheet = cv2.resize(sheet, (2400, int(sheet.shape[0] * 2400 / sheet.shape[1])))
    p = out / f"{Path(a.video).stem}_planche.jpg"
    cv2.imwrite(str(p), sheet)
    print(f"Planche : {p}")


if __name__ == "__main__":
    main()
