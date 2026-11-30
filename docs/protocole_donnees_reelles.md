# Protocole de travail sur données réelles

Ce document fixe **comment** les chiffres du projet sont obtenus. Il est à citer dans le
mémoire (méthodologie) et à respecter par toute l'équipe.

## 1. Principes

1. Tout résultat présenté provient de **vidéos réelles** listées dans `data/manifeste.csv`,
   avec la caméra, la date, l'heure, la condition et la durée.
2. La scène synthétique (`python -m vision selftest`) sert **uniquement** aux tests
   automatiques du code. Elle n'est jamais un résultat d'évaluation.
3. **Découpage par caméra** : une caméra appartient soit à `reglage`, soit à `test`, jamais
   aux deux. `python -m vision manifest check` refuse un manifeste qui viole cette règle.
4. Les seuils se règlent sur `reglage`. `test` est mesuré **une seule fois**, après avoir
   figé les réglages (commit noté dans le rapport). Ne jamais revenir régler après avoir vu `test`.
5. Les échecs sont rapportés (nuit, pluie, occlusions, faible résolution). Aucun chiffre
   n'est arrondi favorablement ni extrapolé ; « — » signifie « non mesuré ».

## 2. Sources et collecte

| Source | Accès | Remarque |
|---|---|---|
| 511 Wisconsin, Géorgie, New York, Louisiane | API gratuite avec clé, champ `VideoUrl` (HLS) | souvent 320p à 480p, 10 à 15 img/s, caméras orientables |
| Caltrans (Californie) | liste publique de flux | lire leurs conditions d'utilisation |
| Vidéos libres de droits (Pexels, Pixabay) | téléchargement | noter la licence et l'URL dans `notes` |

- Enregistrement : `python -m vision collect` (ffmpeg `-c copy`, segments de 10 min, convertis en .mp4).
- Objectif de couverture : 6 à 10 caméras ; jour, heure de pointe, nuit, pluie ; autoroute et carrefour.
- Fiche par clip (catalogue) : caméra, date, heure, durée, météo, caméra bougée (oui/non).
- On analyse les flux, on ne les rediffuse pas ; les clips restent en local (`data/` hors Git).

### Clips filmés par une caméra qui bouge
`python -m vision stabilize` recale chaque image sur la première (ORB + homographie RANSAC).
À utiliser quand le mouvement de la caméra dépasse quelques pixels ; noter dans la colonne
`notes` du manifeste « stabilisé, résiduel moyen X px » et conserver le journal CSV produit.
Toutes les annotations (zones, calibration, vérités terrain) se font alors sur la vidéo stabilisée.

## 3. Vérités terrain

### 3.1 Comptage (`tools/annotate_counts.py`)
- Unité : franchissement de la ligne de comptage de la fiche par le **bas du véhicule** (comme le moteur).
- Au moins 10 min annotées par clip ; noter l'annotateur. Un second annotateur recompte
  5 min d'un même clip pour mesurer l'accord entre humains (écart à rapporter).
- Indicateur : exactitude = 1 − Σ|compté − réel| / Σ réel, cumulée par clip et par sens
  (les erreurs ne se compensent pas entre clips). Objectif ≥ 95 % de jour, ≥ 85 % de nuit.

### 3.2 Vitesse (`tools/annotate_speed.py`)
- Chronométrage image par image entre deux repères au sol de distance connue, mesurée sur
  Google Earth (tirets américains : 3,05 m de trait et 9,14 m d'intervalle, à vérifier sur place).
- Incertitude de la référence = v × (1/fps) / durée du trajet ; elle figure dans le fichier
  et dans le rapport. Viser un trajet de 1 s ou plus (au moins 3 cycles de tirets sur autoroute).
- Au moins 30 véhicules par caméra calibrée. Indicateur : erreur absolue moyenne
  (objectif ≤ 5 km/h), plus le biais moyen et le 90e centile.
- Option : comparer la vitesse moyenne à celle des boucles Caltrans PeMS proches d'une caméra Caltrans.

### 3.3 Événements (`<clip>_evenements.csv`)
- Types : `speeding`, `wrong_way`, `no_stopping`, `red_light`, `stopped_vehicle`, `congestion`,
  `camera_moved`, `source_degraded` ; avec instants de début et de fin, voie ou zone, description.
- Les infractions réelles sont rares sur 511 : rassembler aussi les situations réelles qui s'en
  approchent (arrêt sur la bande d'arrêt d'urgence, véhicule de service arrêté, bouchon,
  caméra repositionnée par l'opérateur), et le dire explicitement dans le mémoire.
- Fichier avec seulement l'en-tête = « aucun événement » : nécessaire pour mesurer les fausses alertes.
- Fenêtre d'appariement : de 3 s avant le début jusqu'à la fin + le délai propre à la règle
  (35 s pour un véhicule arrêté, 15 s pour un arrêt interdit, 75 s pour une congestion, 5 s sinon).
- Conclusions seulement avec au moins 10 événements réels (rappel) et au moins 1 h annotée
  (fausses alertes) ; en dessous, le rapport affiche « non concluant ».

### 3.4 Détection et suivi (CVAT)
- 300 à 500 images de test (jour et nuit), classes : `car`, `motorcycle`, `bus`, `truck`.
- Guide d'annotation : boîte serrée sur la carrosserie visible ; véhicule coupé au bord de
  l'image annoté s'il est visible à plus de 50 % ; véhicule de moins de 12 px de haut dans
  l'image réduite (960 px de large) non annoté ; occlusion > 70 % : décocher « visible »
  (exclu de la mesure).
- Pistes : utiliser le mode « track » de CVAT avec interpolation, sur 6 à 10 séquences de
  1 à 2 min, toutes les images (pas d'images sautées).
- Export : **MOT 1.1**. Indicateurs : mAP@50 (objectif ≥ 0,85 de jour) et IDF1 (objectif ≥ 0,70).

### 3.5 Plaques (`tools/eval_plates.py`)
- Les plaques sont illisibles sur les flux 511 (quelques pixels) : la lecture est évaluée sur
  un jeu public d'images de plaques françaises (Roboflow Universe, licence à vérifier), avec
  le texte saisi à la main. Objectif : ≥ 90 % de plaques entières exactes.

## 4. Calibration
- Au moins 4 points au sol + au moins 2 points de contrôle non utilisés pour le calcul.
- Rapporter l'erreur moyenne aux points de contrôle (objectif ≤ 0,5 m).
- Recalibrer après chaque incident « caméra déplacée » ; la version de calibration utilisée
  figure dans chaque rapport.

## 5. Performance
- `python -m vision bench --cameras 4 --seconds 300 --backend yolo` sur un clip réel,
  PC branché sur secteur, mode d'alimentation « meilleures performances ». Rapporter les
  images/s par caméra après échauffement (objectif ≥ 5 par caméra pour 4 caméras).
- Latence image → alerte : champ `latency_ms` de chaque événement (objectif < 2 s, hors
  retard propre au HLS, qui est de 5 à 30 s et doit être mentionné).

## 6. Traçabilité
Chaque rapport (`resultats/<split>_<date>/rapport.md`) contient : la date, le commit Git, le
manifeste, le tableau des clips (vidéo, caméra, condition, météo, durée analysée, backend,
modèle) et la liste de ce qui n'a pas été mesuré. Seuls ces rapports sont versionnés.
