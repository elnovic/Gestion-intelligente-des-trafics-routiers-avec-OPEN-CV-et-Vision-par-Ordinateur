# Gestion intelligente des trafics routiers avec OpenCV et vision par ordinateur

Moteur d'analyse multi-caméras du trafic routier, sans entraînement de modèle, qui tourne sur un
PC sans GPU dédié (Intel Core i7 + carte graphique intégrée Iris Xe, via OpenVINO).

| Module | Solution |
|---|---|
| Détection des véhicules | YOLO26 (COCO : voiture, moto, bus, camion, feu tricolore) |
| Accélération | Export OpenVINO, inférence sur `intel:gpu` avec repli automatique sur le processeur |
| Suivi | ByteTrack (ou BoT-SORT) d'Ultralytics |
| Vitesse | Homographie image → sol en mètres, régression sur la trajectoire |
| Comptage, densité | Lignes de comptage par sens et par classe ; occupation, file et vitesse par voie |
| Infractions | Excès de vitesse, contresens, arrêt interdit, feu rouge |
| Incidents | Véhicule arrêté (là où c'est anormal), congestion, caméra déplacée, source dégradée |
| État des feux | Boîte « traffic light » de YOLO puis couleur en HSV, lissée dans le temps |
| Caméra qui bouge | Points d'intérêt ORB + homographie RANSAC par rapport à l'image de référence |
| Plaques | FastALPR à la demande, sur infraction ; texte chiffré (AES-GCM) + empreinte HMAC |
| Preuves | Extrait vidéo avant/après l'événement, plaques floutées, vignette |

## Installation (Windows)

```powershell
git clone https://github.com/elnovic/Gestion-intelligente-des-trafics-routiers-avec-OPEN-CV-et-Vision-par-Ordinateur.git trafic
cd trafic
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

```powershell
# 1. Vérifier que tout marche, sans modèle : scène de test avec infractions + évaluation chiffrée
python tools\make_test_scene.py --out data\test_scene.mp4
python -m vision run configs\cameras\demo_scene_test.yaml --save-video
python tools\evaluate_scene.py

# 2. Même scène avec YOLO26 + OpenVINO (mettre backend: yolo dans une copie de la fiche)
python -m vision export --weights yolo26n.pt

# 3. Une vraie caméra : trouver un flux, dessiner zones et lignes, puis lancer
python -m vision discover --region wi --key VOTRE_CLE_511
python tools\draw_zones.py --source "https://.../playlist.m3u8"
python -m vision run configs\cameras\ma_camera.yaml --show

# 4. Toutes les caméras d'un dossier, un processus chacune
python -m vision run-all configs\cameras --redis redis://localhost:6379/0
```

Une fiche par caméra dans `configs/cameras/` ; modèle commenté :
[`modele_camera_511.yaml.exemple`](configs/cameras/modele_camera_511.yaml.exemple).

Clé de chiffrement des plaques (à garder secrète, jamais dans Git) :

```powershell
python -m vision keygen
setx TRAFIC_PLATE_KEY "<clé affichée>"
```

## Sorties (`outputs/<camera>/`)

| Fichier | Contenu |
|---|---|
| `metrics.jsonl` | chaque seconde : par voie (véhicules, file, occupation, vitesse moyenne, niveau), par ligne (totaux, débit véh/h), état des feux |
| `event.jsonl` | infractions et incidents : type, gravité, piste, vitesse, zone, preuve, statut de plaque |
| `health.jsonl` | changements d'état de la source (STREAMING, DEGRADED, RECONNECTING, OFFLINE…) |
| `summary.json` | bilan : images traitées, images/s, temps d'inférence, comptages, événements |
| `evidence/<camera>/` | extrait `.mp4` et vignette `.jpg` de chaque événement, plaques floutées |

Avec `--redis`, les mêmes messages partent dans les flux Redis `trafic:metrics`, `trafic:events`, `trafic:health`.

## Résultats sur la scène de test (backend OpenCV, sans modèle)

| Critère | Résultat |
|---|---|
| Comptage (4 lignes, 51 véhicules) | 100 % |
| Infractions injectées détectées (vitesse, feu rouge, contresens, arrêt interdit) | 4 / 4, aucun faux positif |
| Vitesse mesurée (90 km/h et 43,2 km/h réels) | 90,1 km/h et 43,2 km/h |

## Tests

```powershell
python -m pytest -q            # 15 tests, dont un test de bout en bout (~1 min)
```

## Organisation

```
vision/       moteur : sources, détection/suivi, géométrie, pistes, mesures, règles,
              feux, scène, preuves, plaques, événements, worker, ligne de commande
configs/      fiches caméras
tools/        scène de test, évaluation, dessin des zones
experiments/  bancs d'essai
tests/        tests automatiques
docs/         architecture et conception
prototype/    prototype initial (référence)
```
