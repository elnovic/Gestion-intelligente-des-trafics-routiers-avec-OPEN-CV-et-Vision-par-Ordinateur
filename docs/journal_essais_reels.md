# Journal des essais sur données réelles

Chaque entrée : date, vidéo, ce qui a été mesuré, avec quel détecteur, et ce qu'on en conclut.
Les vérifications faites avec le détecteur de secours OpenCV ne sont pas des résultats du
système (le système cible utilise YOLO26) : elles sont notées pour la traçabilité.

## 30/11/2026 — PC cible (i7-1355U, Iris Xe)
- Installation : Python 3.12.10, 37 tests du code réussis, OpenVINO voit `CPU` et `GPU`.
- YOLO26n exporté en OpenVINO (640 px) ; inférence sur `GPU.0` : image d'exemple `bus.jpg`
  (4 personnes, 1 bus détectés), 38,0 ms d'inférence sur une seule image, première exécution.
  Ce n'est pas une mesure de débit (voir `bench`).
- FastALPR : modèles de détection et d'OCR européens téléchargés et chargés.

## 30/11/2026 — Clip Pexels n° 16922592 (31 s, 2160×3840, 30 img/s, jour)
- Caméra tenue à la main : dérive mesurée jusqu'à 255 px vertical / 65 px horizontal (en 4K)
  par rapport à la première image. Après stabilisation : résiduel 2,2 px en moyenne,
  11,5 px au maximum (image de 1080 px de large), 0 image non recalée.
- Vérification de plomberie avec le détecteur de secours OpenCV (environnement de
  développement, PAS YOLO26) : 8 alertes « contresens » et 7 passages « approche », tous
  faux (tous les véhicules s'éloignent). Cause observée sur les images : deux véhicules qui
  se suivent fusionnés en une seule boîte ; leur séparation fait sauter le bas de la boîte.
- Correction : contresens jugé sur la tendance de la trajectoire (régression, ≥ 60 % de pas à
  rebours, seuil ≥ 1,5 × hauteur de boîte) ; passage de ligne confirmé sur 2 images.
  Après correction, toujours avec OpenCV : 2 contresens et 4 « approche », dus à des fusions
  qui durent plusieurs images (limite du détecteur de secours, non corrigée volontairement
  pour ne pas sur-ajuster sur ce clip).
- À faire : même clip avec YOLO26 + comptage manuel (`tools/annotate_counts.py`).

## 30/11/2026 — PC cible : stabilisation du clip Pexels n° 16922592
- 930/930 images recalées, aucune reprise ; résiduel 1,7 px en moyenne, 7,7 px au maximum
  (image de 1080 px de large) ; correction maximale 152,3 px. Ces valeurs diffèrent un peu de
  celles de l'environnement de développement (2,2 / 11,5 / 176,9) : versions d'OpenCV
  différentes. Les valeurs du PC cible font foi.
- Premier lancement YOLO26 : échec, le dossier du modèle (`yolo26n_openvino_640`) n'était pas
  reconnu par Ultralytics, qui exige le suffixe `_openvino_model`. Corrigé :
  `yolo26n_640_openvino_model`.

## 30/11/2026 — PC cible : premier passage YOLO26n (OpenVINO, 640 px) sur le clip Pexels n° 16922592 stabilisé
- Clip entier (31 s, analysé à 7,5 img/s, image d'analyse 960×1707), sans calibration.
- Ligne C1 : 36 passages comptés, tous dans le sens « éloignement » (34 voitures, 2 camions),
  0 dans le sens « approche » (correct : tous les véhicules s'éloignent ; le détecteur OpenCV
  en donnait 4 à 7). Exactitude du comptage NON encore mesurée : comptage manuel à faire.
- Cadence de traitement : 12,75 img/s (1 caméra) ; latence image → résultat : 20,6 ms.
- Périphérique d'inférence non relevé (messages de démarrage non conservés) : désormais
  écrit dans la console et dans health.jsonl (champ `device`).

## 30/11/2026 — PREMIÈRE MESURE : comptage sur le clip Pexels n° 16922592 (réglage)
- Conditions : clip stabilisé, 31 s, jour, soleil ; YOLO26n OpenVINO 640 px sur `xpu` (GPU.0),
  analyse à 7,5 img/s, ligne C1 à y = 1250 (image d'analyse 960×1707).
- Référence : comptage manuel complet par Elnovic (40 véhicules, sens « éloignement »).
- Résultat : 37 comptés / 40 → exactitude 0,925 ; précision 1,0 (aucun faux comptage) ;
  rappel 0,925 ; catégorie correcte 94,6 % des passages appariés. Cadence 15,4 img/s.
- Erreurs : 3 véhicules manqués (22,2 s, 28,9 s, 30,5 s). Observation visuelle : le cadre
  apparaît APRÈS la ligne, quand plusieurs véhicules entrent ensemble par le bas de l'image
  (occultation partielle → détection retardée ; ligne trop proche du bord d'entrée).
- Limite : 40 véhicules, un seul clip de réglage : chiffre très imprécis, non concluant
  vis-à-vis de l'objectif (≥ 0,95).
- Variantes à tester (option --set) : ligne plus haute ; analyse à 15 img/s ; les deux.

## 30/11/2026 — Variantes de réglage sur le clip Pexels n° 16922592 (même référence : 40 véhicules)
| Variante | Comptés | Précision | Rappel |
|---|---|---|---|
| A : ligne y=1250, 7,5 img/s (référence) | 37 | 1,00 | 0,925 |
| B : ligne y=1150, 7,5 img/s | 34 | 1,00 | 0,85 |
| C : ligne y=1250, 15 img/s | 40 | 0,95 | 0,95 |
| D : ligne y=1150, 15 img/s | 36 | 1,00 | 0,90 |
- Hypothèse « ligne trop proche du bord d'entrée » réfutée : remonter la ligne dégrade le rappel
  (véhicules plus petits et plus masqués plus loin dans l'image).
- C : le total 40/40 cache 2 oublis et 2 comptages en trop qui se compensent. Conséquence de
  méthode : le rapport affiche désormais oubliés / en trop, rappel et précision, et un objectif
  de comptage n'est atteint que si rappel ET précision l'atteignent aussi.
- À vérifier sur la vidéo : les 2 « en trop » de C sont-ils des doubles comptages, ou des
  véhicules oubliés par le comptage manuel ?
- La colonne « ips de traitement » de ces essais courts est faussée par le temps de chargement
  du modèle ; le coût réel sera mesuré avec `bench`.
