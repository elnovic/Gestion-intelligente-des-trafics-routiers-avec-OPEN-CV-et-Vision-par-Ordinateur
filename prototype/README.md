# Gestion intelligente du trafic routier — OpenCV & vision par ordinateur

Pipeline temps réel : **flux vidéo → détection → suivi → mesures de trafic → contrôle adaptatif des feux**.

```
VideoSource ──► Détecteur ──► IoUTracker ──► SpeedEstimator ──► CountingLine / LaneZone ──► SignalController
(fichier, HLS,   (YOLO ou     (SORT léger,    (px/m ou            (comptage par sens,         (vert min/max,
 RTSP, webcam)    MOG2)        IDs stables)    homographie)        occupation, files)          gap-out, anti-famine)
                                                                              │
                                                       annotated.mp4 · metrics.csv · events.csv · summary.json
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Démarrage rapide (hors-ligne, sans GPU)

```bash
python tools/make_synthetic_video.py --out data/synthetic.mp4 --seconds 120   # carrefour simulé + vérité terrain
python main.py --config config/synthetic.yaml --out outputs/synthetic
python tools/evaluate.py --gt data/synthetic_groundtruth.json --events outputs/synthetic/events.csv
python tools/simulate_signals.py --minutes 60 --seeds 5                         # feux fixes vs adaptatifs
python -m pytest -q tests
```

## Sur une vraie caméra

```bash
# 1. Lister les caméras qui ont un flux vidéo live (clé API gratuite sur le portail 511)
python main.py discover --region wi --key VOTRE_CLE          # ny | ga | wi | la

# 2. Dessiner lignes et zones sur une image de la caméra choisie
python tools/draw_zones.py --source "https://.../playlist.m3u8"

# 3. Coller le YAML dans config/live_511.yaml puis lancer
python main.py --config config/live_511.yaml --show
```

`--source` accepte un fichier, un index de webcam (`0`), une URL HLS/RTSP. Les flux live sont lus
dans un thread qui ne garde que la dernière image (pas de retard cumulé) avec reconnexion
automatique.

## Sorties

| Fichier | Contenu |
|---|---|
| `annotated.mp4` | vidéo annotée (boîtes, IDs, vitesses, zones colorées par niveau, état des feux) |
| `metrics.csv` | chaque seconde : véhicules, file, occupation et niveau par voie, phase des feux |
| `events.csv` | chaque franchissement de ligne : temps, ID, sens, classe, vitesse |
| `summary.json` | totaux, état final des voies, historique des changements de phase |

## Résultats de référence (vidéo synthétique 120 s, détecteur MOG2)

- Comptage : 51/51 véhicules, précision 1,00, rappel 1,00
- Vitesse : MAE 2,1 km/h (biais −2 km/h, dû à la fenêtre de 1 s pendant les accélérations)
- Feux adaptatifs vs cycle fixe 25/25 s, attente moyenne (simulation 60 min × 5 graines) :

| Scénario | Fixe | Adaptatif |
|---|---|---|
| Équilibré | 26 s | 18 s |
| Axe principal chargé | 360 s (sursaturé) | 14 s |
| Heure de pointe | 220 s | 28 s |
| Nuit | 15 s | 7 s |

Le cycle fixe de comparaison est un partage égal 25/25 s ; un plan fixe optimisé (Webster)
réduirait l'écart sur les scénarios déséquilibrés.

## Choix techniques

- **YOLO vs MOG2** : MOG2 (OpenCV pur) convient à une caméra fixe et sert de base de référence ;
  YOLO est nécessaire en conditions réelles (ombres, nuit, occlusions, classification).
- **Véhicules arrêtés** : avec MOG2, `learning_rate` bas et `background_ratio: 0.5` évitent qu'une
  file au rouge soit absorbée dans l'arrière-plan ; un noyau de fermeture petit évite de fusionner
  des véhicules pare-chocs contre pare-chocs.
- **Comptage robuste** : test de franchissement à demi-plans semi-ouverts : un véhicule arrêté
  exactement sur la ligne est compté une fois, ni zéro ni deux.
- **Feux** : vert proportionnel à la demande, gap-out, repos au vert, anti-famine, et séquence
  vert → jaune → rouge intégral vérifiée par les tests.

## Structure

```
traffic/   sources · detection · tracking · analytics · signal_control · visualize · pipeline
tools/     make_synthetic_video · evaluate · simulate_signals · draw_zones
config/    synthetic.yaml · live_511.yaml
tests/     tests unitaires (géométrie, suivi, vitesse, zones, logique des feux)
```

## Feuille de route

1. Valider YOLO + ByteTrack sur des flux 511 et UA-DETRAC ; fine-tuning sur images de caméras de trafic
2. Calibration automatique de l'homographie à partir des marquages au sol
3. Détection d'incidents (véhicule arrêté hors file, contresens) et de véhicules d'urgence
4. Couplage avec SUMO (TraCI) pour évaluer le contrôleur en boucle fermée sur un réseau réaliste
5. Apprentissage par renforcement pour le contrôle des feux, avec le contrôleur actuel comme référence
6. Tableau de bord temps réel (FastAPI + WebSocket) et déploiement sur Jetson
