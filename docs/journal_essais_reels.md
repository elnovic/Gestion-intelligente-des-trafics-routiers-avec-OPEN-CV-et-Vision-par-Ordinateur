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

## 30/11/2026 — Second comptage indépendant et analyse des erreurs (clip Pexels n° 16922592)
- Second annotateur (Claude), méthode différente : diagramme espace-temps sur la ligne C1
  (rangée de pixels de la ligne empilée image par image), cas douteux vérifiés sur les images.
- Accord : 40 / 40 véhicules appariés, catégories identiques (37 voitures, 2 camions :
  porteur et citerne, 1 moto). Les instants d'Elnovic précèdent de 0,3 à 0,6 s ceux du second
  comptage : appui au passage de l'AVANT du véhicule au lieu du BAS/ARRIÈRE (référence du
  système). Protocole précisé dans l'outil de comptage.
- Variante C (15 img/s) : oubliés 22,22 s (la moto, aussi oubliée en A : défaut de détection)
  et 30,46 s (franchissement à ~30,95 s, confirmation impossible avant la fin du clip à 31,0 s :
  artefact de fin de clip) ; en trop 25,93 s (aucun véhicule dans les deux comptages : double
  comptage probable du camion-citerne coupé par le bord gauche) et 17,05 s (porteur blanc ou
  erreur d'appariement, à vérifier).
- Corrections de l'évaluation : appariement optimal (hongrois) au lieu du plus proche ;
  passages franchis mais non confirmés comptés à la fin du flux.

## 30/11/2026 — Cause des comptages en trop : cadres imbriqués sur les véhicules longs
- Passages du système (variante C, 15 img/s) : à 16,98 s, deux passages « truck » au MÊME
  instant (pistes 243 et 272) puis un troisième à 17,05 s (piste 288), pour un seul camion
  porteur (+ une voiture) ; entre 24,9 et 25,9 s, trois passages « car » (394, 406, 400) pour
  un seul camion-citerne coupé par le bord gauche de l'image.
- Cause : un même véhicule long reçoit plusieurs cadres (cabine / ensemble, parties visibles) ;
  le NMS de YOLO (IoU 0,5, par catégorie) garde un petit cadre inclus dans un grand, et un
  « truck » et un « car » superposés.
- Correction (réglable dans la fiche) : NMS sans distinction de catégorie ; suppression des
  cadres contenus à ≥ 80 % dans un cadre plus grand, appliquée AVANT le suivi.
- Même résultat avec les deux références (Elnovic, Claude) : les erreurs viennent du système.

## 30/11/2026 — Avec le filtre des cadres imbriqués (référence Elnovic, 40 véhicules)
| Variante | Comptés | Oubliés (t, réf. Elnovic) | En trop | img/s traitées (1 caméra) |
|---|---|---|---|---|
| A2 : 7,5 img/s, 640 px | 37 | 18,59 / 27,56 / 30,0 | 0 | 15,91 |
| C2 : 15 img/s, 640 px | 38 | 18,59 / 30,0 | 0 | 21,77 |
| E : 15 img/s, 960 px | 38 | 18,59 / 30,0 | 0 | 9,76 |
- Démarrage : « cadres imbriqués >= 0.80 supprimés (avant le suivi) » : filtre actif avant ByteTrack.
- Plus aucun comptage en trop : précision 1,0 dans les trois variantes.
- 960 px : aucun gain sur ce clip pour une vitesse divisée par ~2,2 → écarté pour l'instant.
- 15 contre 7,5 img/s : 1 véhicule d'écart sur 40, non significatif ; à trancher sur des clips
  plus longs et selon le coût mesuré avec 4 caméras simultanées (`bench`).

## 30/11/2026 — Comptage C2 contre la référence « arrière » (Claude) et banc 4 caméras
- C2 (15 img/s, filtre) : 38/40, 0 en trop. Oubliés : la moto (22,2 s, jamais détectée : seule
  vraie erreur) et la dernière voiture (30,95 s, franchissement dans les dernières images du clip
  à 31,0 s : artefact de fin de vidéo). Soit 1 erreur réelle sur 39 véhicules comptables.
- Banc, 4 caméras simultanées, 300 s, clip stabilisé 1080×1920 à 30 img/s, secteur :
  7,5 img/s visées → 7,40 à 7,59 par caméra (30,1 au total) ; 15 visées → 11,98 à 12,18 (48,3).
- Lecture : à 7,5 img/s analysées, chaque caméra décode 30 img/s de 1080×1920 (le temps réel du
  clip). Le débit mesuré est limité par le DÉCODAGE vidéo, pas par YOLO : il n'est pas
  représentatif des flux 511 (320 à 480 px de haut). À refaire sur des clips 511.
- Optimisation : images non analysées sautées avec grab() (sans conversion) : lecture 1,5×
  plus rapide sur ce clip (409 contre 273 img/s, environnement de développement, 2 cœurs).

## 30/11/2026 — Banc 4 caméras après optimisation de la lecture ; sources réelles accessibles
- Banc (clip Pexels 1080×1920 à 30 img/s, 4 caméras, 300 s, secteur), 7,5 img/s visées :
  11,68 à 11,92 img/s par caméra (47,4 au total), contre 7,40 à 7,59 avant (×1,57) : cadence tenue.
- Sources : 511wi.gov bloque les connexions hors des États-Unis (erreur 403 CloudFront) ;
  511ny.org et 511ga.org accessibles (clé 511GA demandée, en attente d'approbation) ; les URL
  de flux de la documentation sont périmées. TfL JamCams (Londres) accessible : extrait de
  Piccadilly Circus modifié à 23:38:40 GMT, 352×288, 25 img/s, 260 images (10,4 s).

## 01/12/2026 — Première collecte TfL de nuit (00:12 – 01:07 heure de Londres)
- 8 caméras, 12 passages espacés de 5 min : 67 extraits (≈ 10 s chacun, soit ≈ 11 min de vidéo
  de nuit). Renouvellement inégal selon les caméras (motif 8 / 7 / 2 nouveaux extraits par passage).

## 01/12/2026 — Catégories et motards, clip Pexels n° 16922592 (réglage, référence Elnovic : 40)
Analyse à 15 img/s, YOLO26n 640 sur xpu (GPU.0), commit c43724d, 31,0 s de vidéo de jour.

| Variante | Comptés | Oubliés (t) | En trop | Rappel | Précision | img/s (1 caméra) |
|---|---|---|---|---|---|---|
| F : vote pondéré par la surface (nouveau défaut) | 38 | 2 (18,59 ; 30,0) | 0 | 0,95 | 1,0 | 13,78 |
| G : F + motards | 39 | 1 (instant non relevé : rapport coupé sur la capture) | 0 | 0,975 | 1,0 | 12,2 |
| H : ancien vote (confiance seule) | 38 | 2 | 0 | 0,95 | 1,0 | 14,42 |

- F et H ne diffèrent que par la catégorie, que le rapport n'affichait pas encore : l'effet du
  vote pondéré **n'est pas mesuré** (à refaire avec la section « Catégories » du rapport).
- G : un véhicule oublié de plus est retrouvé, sans comptage en trop, sur CE clip. Un seul clip
  de réglage : pas de conclusion générale ; à vérifier sur les clips de test, en particulier
  avec des piétons et des cyclistes.
- Diagnostic image par image (`tools/voir_detections.py`) : la moto vue de dos est détectée
  « motorcycle » à 0,19 / 0,22 / 0,34 (21,6 / 22,0 / 22,4 s), sous le seuil de 0,25 aux deux
  premiers instants, alors que le motard est détecté « person » à 0,34 / 0,45 / 0,49. Les deux
  camions sont « truck » quand ils sont proches (0,73 à 16,8 s ; 0,53 à 25,2 s).

## 01/12/2026 — API 511GA (clé développeur reçue)
- `discover --portal ga --refresh --fields` (19:09 et 19:11, heure du PC) : 4331 vues de caméra,
  **0 avec flux vidéo**. Champs reçus — caméra : Direction, Id, Latitude, Location, Longitude,
  Name, Roadway, SortOrder, Source, SourceId, Views ; vue : Description, Id, SortId, Status, Url.
  Pas de champ VideoUrl, alors que l'exemple de la documentation de 511GA en montre un :
  l'API ne fournit aujourd'hui que des images fixes, inutilisables pour le suivi et le comptage.
- Suite : Caltrans (données ouvertes CWWP2, champ `streamingVideoURL`, sans clé) et 511NY
  (champ `VideoUrl` documenté, clé à demander).

## 01/12/2026 — Caméras Caltrans accessibles depuis le Bénin (20:13 heure du PC, 12:13 à Los Angeles)
- `discover --portal ca --refresh` : 3443 vues de caméra, dont 2200 avec flux vidéo HLS et 1243
  avec image fixe seulement. Sans clé.
- Recherche « I-405 » (81 caméras), lecture testée sur les 5 premières (ffprobe, en-tête du flux) :
  d7-267 1280×720 30 img/s ; d7-323 1280×720 7 img/s ; d7-324 illisible (404 Not Found) ;
  d7-325 1280×720 15 img/s ; d7-327 768×432 15 img/s. Soit 4 flux lisibles sur 5.
- Première source vidéo en direct, en haute définition, utilisable depuis le PC : à préférer aux
  images fixes de 511GA. Cadences hétérogènes (7 à 30 img/s) : la fiche prend min(7,5 ; cadence).
