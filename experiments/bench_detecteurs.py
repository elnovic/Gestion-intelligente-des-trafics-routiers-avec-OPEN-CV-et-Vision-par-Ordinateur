"""Banc d'essai des détecteurs pré-entraînés sur ton PC (étape 1).

Compare YOLO26 nano / small en PyTorch, puis exportés en OpenVINO
sur le processeur (intel:cpu) et sur la carte graphique intégrée Iris Xe (intel:gpu).

Installation :
    pip install ultralytics openvino

Utilisation (une vidéo de trafic locale ou une URL de flux HLS) :
    python bench_detecteurs.py --source ma_video.mp4 --frames 200
"""
import argparse
import csv
import platform
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

VEHICULES = [2, 3, 5, 7]  # COCO : voiture, moto, bus, camion


def lire_images(source, n):
    est_url = str(source).lower().startswith(("http://", "https://", "rtsp://"))
    if not est_url and not Path(source).is_file():
        raise SystemExit(f"Fichier introuvable : {source}\n"
                         "Vérifie le chemin (ex. : dir C:\\projets\\videos) ou passe une URL de flux.")
    cap = cv2.VideoCapture(source)
    images = []
    while len(images) < n:
        ok, img = cap.read()
        if not ok:
            break
        images.append(img)
    cap.release()
    if not images:
        raise SystemExit(f"Aucune image lue depuis {source}")
    return images


def mesurer(model, images, device, imgsz, warmup=10):
    kw = dict(classes=VEHICULES, imgsz=imgsz, verbose=False)
    if device:
        kw["device"] = device
    for img in images[:warmup]:
        model.predict(img, **kw)
    n_det, t0 = 0, time.perf_counter()
    for img in images:
        n_det += len(model.predict(img, **kw)[0].boxes)
    dt = time.perf_counter() - t0
    return 1000 * dt / len(images), len(images) / dt, n_det / len(images)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--models", nargs="+", default=["yolo26n.pt", "yolo26s.pt"])
    a = ap.parse_args()

    images = lire_images(a.source, a.frames)
    print(f"{len(images)} images {images[0].shape[1]}x{images[0].shape[0]} | {platform.processor()}")
    lignes = []
    for poids in a.models:
        configs = [("PyTorch", YOLO(poids), None)]
        dossier_ov = Path(poids).stem + "_openvino_model"
        if not Path(dossier_ov).exists():
            YOLO(poids).export(format="openvino", imgsz=a.imgsz)
        for device in ("intel:cpu", "intel:gpu"):
            configs.append((f"OpenVINO {device}", YOLO(dossier_ov, task="detect"), device))
        for nom, model, device in configs:
            try:
                ms, fps, det = mesurer(model, images, device, a.imgsz)
                lignes.append([poids, nom, round(ms, 1), round(fps, 1), round(det, 1)])
                print(f"{poids:<12}{nom:<20}{ms:7.1f} ms/image {fps:6.1f} img/s  {det:5.1f} véhicules/image")
            except Exception as e:  # p. ex. pilote GPU Intel absent
                print(f"{poids:<12}{nom:<20}échec : {e}")

    with open("bench_resultats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modele", "backend", "ms_par_image", "images_par_s", "vehicules_par_image"])
        w.writerows(lignes)
    print("Résultats enregistrés dans bench_resultats.csv")


if __name__ == "__main__":
    main()
