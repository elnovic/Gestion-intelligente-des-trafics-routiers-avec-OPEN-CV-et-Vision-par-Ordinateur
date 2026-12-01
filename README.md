# Gestion intelligente des trafics routiers avec OpenCV et vision par ordinateur

Projet de fin d'études — Elnovic · Armelle · Reine. Prototype de recherche.

Plateforme qui analyse des vidéos de circulation **réelles** (flux publics 511 en direct,
ou clips enregistrés) sur un PC portable sans GPU dédié (Intel Core i7-1355U, Iris Xe,
32 Go) : détection et suivi des véhicules, comptage, mesures par voie, vitesse,
infractions, incidents, preuves floutées, lecture de plaque à la demande et interface
opérateur. Aucun modèle n'est entraîné : YOLO26 (COCO) + OpenVINO, ByteTrack, FastALPR,
OpenCV. La valeur ajoutée de l'équipe est la logique métier et l'évaluation rigoureuse.

> **État au 30/11/2026 : aucun résultat sur données réelles n'a encore été mesuré.**
> Le code est complet et testé automatiquement, mais la détection YOLO26/OpenVINO et la
> lecture de plaques FastALPR n'ont jamais été exécutées (environnement de développement
> sans accès réseau). Les premiers chiffres viendront des étapes du
> [guide PC](docs/guide_pc_windows.md).

## Démarrer

- **Sur ton PC (Windows), étape par étape :** [docs/guide_pc_windows.md](docs/guide_pc_windows.md)
- **Protocole données réelles** (collecte, annotation, vérité terrain, découpage, rigueur) :
  [docs/protocole_donnees_reelles.md](docs/protocole_donnees_reelles.md)

```powershell
py -3.12 -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -m "not slow"             # tests du code (≈ 5 s)
python -m vision -h                         # toutes les commandes
```

## Chaîne de travail sur données réelles

| Étape | Commande / outil | Produit |
|---|---|---|
| Trouver des caméras | `python -m vision discover --portal wi --key <clé>` | fiches YAML de départ |
| Enregistrer des clips | `python -m vision collect --camera-id ... --uri ...m3u8` | `data/clips/<caméra>/*.mp4` + `catalogue.csv` |
| Voies, lignes, zones | `python tools\draw_zones.py --config ...` | fiche caméra complétée |
| Calibration au sol | `python tools\calibrate.py --config ...` (points de contrôle inclus) | `calibrations/<caméra>/vNNN.yaml` |
| Vérité terrain : comptage | `python tools\annotate_counts.py ...` | `*_comptage.csv` |
| Vérité terrain : vitesse | `python tools\annotate_speed.py --distance ...` | `*_vitesses.csv` (avec incertitude) |
| Vérité terrain : événements | saisie à la main ([modèle](modeles/evenements_exemple.csv)) | `*_evenements.csv` |
| Vérité terrain : détection/suivi | CVAT → export « MOT 1.1 » | `*_cvat_mot.zip` |
| Manifeste + découpage par caméra | `python -m vision manifest init` puis `check` | `data/manifeste.csv` |
| Réglage des seuils | `python -m vision evaluate --split reglage` | `resultats/reglage_*/rapport.md` |
| Mesure finale | `python -m vision evaluate --split test` (une fois) | `resultats/test_*/rapport.md` |
| Plaques | `python tools\eval_plates.py ...` (jeu de plaques françaises) | `resultats/plaques.json` |
| Débit 4 caméras | `python -m vision bench --config ... --cameras 4 --backend yolo` | images/s par caméra |
| Exploitation | `.\lancer.ps1` (site + lien public https) ou `.\lancer.ps1 -Local` | ajout de vidéos, tracé des zones, direct, résultats : [docs/deploiement.md](docs/deploiement.md) |

Chaque rapport indique, pour chaque chiffre, la vidéo, la durée et la condition (jour, nuit,
pluie...), liste ce qui n'a pas été mesuré, et refuse de conclure sur des bases trop
petites (moins d'1 h annotée pour les fausses alertes, moins de 10 événements pour le rappel).

`python -m vision selftest` lance une **scène synthétique** qui sert uniquement à vérifier
que le code fonctionne (les règles se déclenchent). Ses chiffres ne sont pas une évaluation
et ne doivent pas apparaître comme résultats dans le rapport.

## Organisation du dépôt

```
vision/                 moteur (python -m vision)
  config.py             fiche YAML d'une caméra, validée au chargement
  worker.py             CameraWorker : traitement d'une caméra ; supervisor.py : un processus par caméra
  sources/              VideoSource (fichier, webcam, HLS, RTSP ; reconnexion 1→60 s), qualité d'image, découverte 511
  detection/            YoloTracker (YOLO26 + OpenVINO + ByteTrack, repli GPU→CPU), détecteur OpenCV de secours
  geometry/             calibration par homographie, versionnée, retour arrière
  tracking/             trajectoires image + sol, vitesse (régression 1,5 s + médiane)
  measures/             comptage par ligne, occupation / file / vitesse / niveau par voie
  scene/                état des feux (HSV), déplacement de caméra (ORB + RANSAC)
  rules/                8 règles : vitesse, contresens, arrêt interdit, feu rouge, véhicule arrêté, congestion, caméra déplacée, source dégradée
  plates/ privacy/      lecture de plaque à la demande ; chiffrement AES-256-GCM + empreinte HMAC
  evidence/ publish/    extraits floutés avant écriture ; Redis Streams ou JSON Lines
  web/                  interface opérateur / administrateur (Flask + SQLite)
  realdata/             collecte, manifeste, vérités terrain, évaluation sur données réelles
  evaluation/           métriques (mAP@50, IDF1, comptage, vitesse, règles), banc de performance
  simulation/           scène synthétique pour les TESTS du code uniquement
tools/                  outils graphiques : zones, calibration, comptage manuel, chronométrage, plaques
configs/cameras/        une fiche YAML par caméra (modèle : modele_camera_511.yaml.exemple)
modeles/                modèles de fichiers CSV (manifeste, événements, plaques)
resultats/              rapports d'évaluation versionnés
docs/                   architecture, conception UML, guide PC, protocole données réelles
tests/                  tests automatiques
prototype/              premier prototype (référence, non maintenu)
```

## Confidentialité

Les flux publics sont analysés, jamais rediffusés (respecter les conditions de chaque
portail). Plaques floutées dans toute image écrite sur disque ou affichée ; texte des plaques
chiffré, lié à l'événement, déchiffrable seulement par un compte autorisé avec motif
journalisé ; conservation limitée (`python -m vision purge`). Clé : variable
d'environnement `TRAFIC_PLATE_KEY`, jamais dans Git. Prototype de recherche, pas un outil de
verbalisation (la lecture de plaques à des fins de répression est réservée aux autorités).
