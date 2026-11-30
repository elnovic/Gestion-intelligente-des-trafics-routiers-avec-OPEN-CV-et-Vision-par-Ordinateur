"""Évaluation de la lecture de plaques (FastALPR) sur un jeu d'images RÉELLES.

    python tools\\eval_plates.py --images data\\plaques\\images --labels data\\plaques\\plaques.csv

plaques.csv (« ; ») : ``fichier;plaque`` — texte saisi à la main, ex. ``img_001.jpg;AB-123-CD``.
Mesure : exactitude sur la plaque ENTIÈRE (normalisée : majuscules, sans tiret ni espace),
taux de plaques non détectées, et erreurs listées. Les textes lus ne sont affichés que
dans le rapport local (jeu public de test), jamais stockés en base.
"""
import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from vision.privacy.vault import normalize_plate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--ocr-model", default="european-plates-mobile-vit-v2-model")
    ap.add_argument("--detector-model", default="yolo-v9-t-384-license-plate-end2end")
    ap.add_argument("--out", default="resultats/plaques.json")
    a = ap.parse_args()
    from fast_alpr import ALPR
    alpr = ALPR(detector_model=a.detector_model, ocr_model=a.ocr_model)
    with open(a.labels, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    ok = nodet = 0
    errors = []
    for r in rows:
        img = cv2.imread(str(Path(a.images) / r["fichier"]))
        if img is None:
            errors.append({"fichier": r["fichier"], "erreur": "image illisible"})
            continue
        res = [x for x in alpr.predict(img) if x.ocr and x.ocr.text]
        if not res:
            nodet += 1
            errors.append({"fichier": r["fichier"], "attendu": r["plaque"], "lu": None})
            continue
        best = max(res, key=lambda x: x.detection.confidence)
        lu, att = normalize_plate(best.ocr.text), normalize_plate(r["plaque"])
        if lu == att:
            ok += 1
        else:
            errors.append({"fichier": r["fichier"], "attendu": att, "lu": lu})
    n = len(rows)
    rep = {"images": n, "exactitude_plaque_entiere": round(ok / n, 4) if n else None,
           "non_detectees": nodet, "objectif": ">= 0.90", "ocr_model": a.ocr_model, "erreurs": errors}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{ok}/{n} plaques entières exactes ({rep['exactitude_plaque_entiere']}), {nodet} non détectées -> {a.out}")


if __name__ == "__main__":
    main()
