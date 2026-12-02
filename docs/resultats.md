# Résultats sur données réelles — bilan pour le mémoire

Ce document ne reprend QUE des mesures faites sur des vidéos réelles, avec le système cible
(YOLO26n exporté en OpenVINO, 640 px, sur l'Iris Xe du PC i7-1355U). Chaque chiffre renvoie à
une entrée datée de [journal_essais_reels.md](journal_essais_reels.md), qui donne la vidéo,
sa durée et ses conditions. Les essais sur la scène synthétique (tests du code) et avec le
détecteur de secours OpenCV n'y figurent pas.

> **Portée.** Toutes les mesures de comptage viennent d'UN seul clip de jour, de 31 s, avec
> 40 véhicules, utilisé pour le RÉGLAGE. Elles montrent que la chaîne fonctionne et
> orientent les réglages ; elles ne constituent pas une évaluation finale (ensemble
> « test » jamais vu pendant le réglage, plusieurs caméras et conditions). Voir « Non mesuré ».

## 1. Matériel et cadence

| Mesure | Valeur | Conditions | Journal |
|---|---|---|---|
| Inférence YOLO26n 640 px, une image | 38,0 ms | `bus.jpg`, GPU.0, première exécution | 30/11 |
| Cadence, 1 caméra, clip Pexels | 12,2 à 21,8 img/s selon la variante | analyse à 7,5 ou 15 img/s | 30/11, 01/12 |
| **4 caméras simultanées**, 7,5 img/s visées | **11,68 à 11,92 img/s par caméra** | banc de 300 s, clip 1080×1920 à 30 img/s, sur secteur, lecture optimisée | 30/11 |
| Latence image → résultat | 20,6 ms (1 caméra) ; 117 ms observée en diffusion en direct | 1re valeur mesurée ; 2e lue sur l'interface | 30/11 ; capture du 01/12 |

Objectif du cahier des charges : au moins 4 caméras à 5 img/s ou plus → **atteint sur fichiers**.
**Pas encore mesuré** : 4 **flux en direct** (Caltrans) avec l'interface et le tunnel en marche.

## 2. Comptage — clip Pexels n° 16922592 (réglage)

Vidéo : 31 s, de jour, soleil, filmée à la main puis stabilisée (résiduel 1,7 px en moyenne).
Deux comptages manuels indépendants (Elnovic ; Claude, par diagramme espace-temps) :
40 véhicules dans les deux cas, 40/40 appariés, catégories identiques (37 voitures, 2 camions,
1 moto).

| Variante | Comptés | Oubliés | En trop | Rappel | Précision |
|---|---|---|---|---|---|
| A : 7,5 img/s, avant le filtre des cadres imbriqués | 37 | 3 | 0 | 0,925 | 1,00 |
| C : 15 img/s, avant le filtre | 40 | 2 | 2 | 0,95 | 0,95 |
| C2 : 15 img/s, avec le filtre | 38 | 2 | 0 | 0,95 | 1,00 |
| F : C2 + vote de catégorie pondéré par la surface | 38 | 2 | 0 | 0,95 | 1,00 |
| G : F + option « motards » | 39 | 1 | 0 | 0,975 | 1,00 |

Analyse des erreurs (vérifiée sur les images) :
- **Doubles comptages des véhicules longs** (variante C) : plusieurs cadres sur un même camion.
  Corrigé par un NMS sans distinction de catégorie et la suppression des cadres imbriqués avant
  le suivi : plus aucun comptage en trop ensuite.
- **La moto vue de dos** : détectée « motorcycle » sous le seuil de confiance (0,19 puis 0,22),
  alors que le motard est détecté « person » (0,34 à 0,49). L'option « motards » la retrouve,
  sans comptage en trop sur ce clip ; non vérifiée en présence de piétons.
- **Le dernier véhicule** franchit la ligne dans les toutes dernières images (30,95 s pour un
  clip de 31,0 s) : artefact de fin de vidéo, pas une erreur de détection.
- Un C total « exact » de 40/40 cachait 2 oublis et 2 doublons qui se compensaient : d'où la
  règle d'évaluation retenue (appariement optimal dans le temps, objectif atteint seulement si
  le rappel ET la précision l'atteignent).

Exactitude de la catégorie : 94,6 % des passages appariés (variante A). L'effet du vote pondéré
sur la catégorie n'est pas encore mesuré.

## 3. Sources de vidéos réelles

| Source | Résultat |
|---|---|
| 511WI | bloqué hors des États-Unis (403 CloudFront) |
| 511GA (clé obtenue) | 4331 vues de caméra, **0 flux vidéo** : images fixes seulement, inutilisables pour le suivi |
| TfL JamCams (Londres) | accessible ; extraits de ≈ 10 s en 352×288 ; 67 extraits de nuit collectés |
| **Caltrans CWWP2** (sans clé) | 3443 vues, 2200 avec flux vidéo ; 4 flux sur 5 testés lisibles depuis le Bénin, 768×432 à 1280×720, 7 à 30 img/s. Des refus 403 apparaissent sur les longues sessions d'enregistrement : la collecte ouvre désormais une session par clip (non encore revérifié) |

## 4. Non mesuré (à ne pas présenter comme un résultat)

- Comptage sur l'ensemble **test** (caméras jamais utilisées pour le réglage), de nuit, sous la
  pluie, aux heures de pointe.
- **Vitesses** : aucune caméra calibrée avec des distances réelles ; erreur non mesurée.
- **Règles** (contresens, arrêt interdit, feu rouge, véhicule arrêté, congestion) : aucun
  événement réel annoté ; rappel et fausses alertes par heure non mesurés.
- **Lecture des plaques** : non évaluée (résolution des flux publics trop faible pour la plupart).
- Détection (mAP) et suivi (IDF1) : aucune annotation image par image.
- Proposition automatique des zones : un seul essai avec YOLO (vidéo « Voie 18 heure »), lignes
  correctes par chaussée ; pas de mesure de qualité.

## 5. Ce que l'on peut affirmer

1. La chaîne complète fonctionne sur le PC cible, sans GPU dédié : vidéo locale ou flux en
   direct → détection, suivi, comptage par sens et par catégorie → interface web avec alertes,
   preuves floutées et lien public.
2. Sur le clip de réglage, le comptage atteint un rappel de 0,95 à 0,975 et une précision de
   1,0, avec deux annotateurs indépendants. Ce n'est pas encore une estimation de la
   performance générale.
3. L'objectif de cadence (4 caméras, au moins 5 img/s) est tenu sur fichiers, avec une marge
   (environ 11,8 img/s par caméra).
4. Les erreurs restantes sont identifiées et expliquées (petits deux-roues vus de dos, fin de
   vidéo). Aucune n'a été corrigée en ajustant les données de test.
