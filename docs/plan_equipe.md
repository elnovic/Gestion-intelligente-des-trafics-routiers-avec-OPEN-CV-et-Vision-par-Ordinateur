# Plan de l'équipe jusqu'à la présentation de lundi

## Décision
La démonstration repose sur des **vidéos locales** : c'est fiable, rejouable, et on choisit des
vidéos où chaque fonction est visible. **Une caméra Caltrans en direct** sert en plus à
prouver le « temps réel ». Plus aucune nouvelle source ni nouvelle fonction : on finalise.

## Ce que le système affiche maintenant, pour chaque véhicule
Page d'une caméra → « Derniers passages » (et tableau de bord, et export CSV) :
**vignette · heure · TYPE · SENS · VITESSE · PLAQUE** (texte chiffré, affiché à la demande
pour les comptes autorisés, vignette avec plaque pixellisée). Sur l'image en direct : cadre
coloré par type, n° de suivi, vitesse, sens après le passage de la ligne, compteur par sens.

Conditions pour que chaque colonne soit remplie :
| Colonne | Condition |
|---|---|
| Type, sens | une ligne de comptage tracée (proposition automatique ou à la main) |
| Vitesse | la caméra **calibrée** (page « Calibrer (vitesse) », méthode rapide du rectangle) |
| Plaque | `TRAFIC_PLATE_KEY` définie **et** véhicule assez grand dans l'image (≥ 120 px de large) avec une plaque nette : vidéo en haute définition, véhicules proches |

## Les 4 vidéos de la démonstration
| # | But | Vidéo | Réglages |
|---|---|---|---|
| V1 | comptage, type, sens, **vitesse** | « Voie 18 heure » (autoroute américaine, 2 sens) | zones automatiques + calibration avec le modèle « Autoroute États-Unis » |
| V2 | **plaques** | à trouver : 4K, véhicules proches et lents (entrée de parking, péage, rue calme, barrière) | une ligne de comptage là où les véhicules sont les plus grands |
| V3 | **alertes** : arrêt interdit, excès de vitesse | à trouver : un véhicule qui s'arrête au bord (bus, taxi) ; V1 pour la vitesse | zone d'arrêt interdit tracée ; limite de vitesse de démonstration (le dire au jury) |
| L1 | **temps réel** | caméra Caltrans (onglet « Caméras 511 ») | zones automatiques |

Une vidéo par caméra : supprimer les doublons (✕ dans « Vidéos et caméras »), par exemple
les deux « voie 18 heure ».

## Répartition
**Elnovic (technique, démonstration)**
1. Fusionner les PR en attente, `git pull`, redémarrer le site (fermer sa fenêtre, `.\lancer.ps1 -Local`).
2. V1 : supprimer le doublon, « Proposer automatiquement », Enregistrer, **calibrer**, « Analyse complète » ; vérifier que la vitesse s'affiche.
3. L1 : ajouter 2 caméras Caltrans, enregistrer leurs zones.
4. Écrire le déroulé de la démo (5 minutes, qui clique sur quoi).

**Armelle (vidéos)**
1. Trouver sur pexels.com 3 candidates pour V2 (mots-clés : « parking entrance cars 4k », « toll booth », « car license plate street ») et 2 pour V3 (« bus stop », « taxi stopping »). Télécharger en 4K.
2. Pour chacune : « Ajouter une vidéo » → zones → « Analyse complète » → regarder la colonne Plaque. Garder celle qui a le plus de plaques « lue ».
3. Noter pour chaque vidéo : titre, auteur Pexels, durée, résultat.

**Reine (vérification, présentation)**
1. Compter à la main les véhicules d'une minute de V1 (`tools\annotate_counts.py`) pour avoir un chiffre de précision honnête ; reprendre ceux du clip Pexels (38–39/40).
2. Préparer les diapositives : problème, architecture, captures de chaque fonction, chiffres mesurés **et limites** (`docs/resultats.md`, section « Non mesuré »).
3. **Enregistrer une vidéo d'écran de la démo complète** (secours si Internet ou le PC lâche).

## Calendrier
- **Vendredi** : site à jour, doublons supprimés, V1 calibrée, recherche des vidéos V2/V3.
- **Samedi** : V2/V3 choisies et configurées, comptage manuel, captures d'écran.
- **Dimanche** : deux répétitions complètes, vidéo de secours enregistrée, PC sur secteur, veille désactivée.
- **Lundi** : arriver tôt, lancer le site 15 min avant (la courbe de débit se remplit).

## Ce qu'il faut dire honnêtement au jury
- Les plaques ne se lisent que sur des véhicules proches en haute définition ; sur les caméras
  publiques (basse résolution), le système l'indique (« trop petite », « illisible »).
- La vitesse dépend de la calibration ; son erreur n'est pas mesurée faute de vitesse de référence.
- Le comptage est mesuré sur peu de vidéos (38–39 sur 40 sur un clip de 31 s).

## Preuve de lecture de plaques (page « Lecture de plaques »)

Deux photos réelles fournies par l'équipe (véhicule à 3 à 5 mètres, plaque lisible, photo nette) :
1. Menu **Lecture de plaques** → déposer la photo, saisir la vraie plaque telle qu'elle est écrite, indiquer l'origine.
2. Le système lit seul puis compare à la plaque saisie. Le résultat s'affiche tel quel : identique, différente, illisible ou aucune plaque détectée.
3. À dire au jury : deux photos démontrent que la chaîne fonctionne sur des plaques lisibles ; ce n'est pas une mesure de précision. Sur les vidéos de stock, la colonne Plaque affichera surtout « trop petite ».
4. Utiliser des véhicules dont le propriétaire est d'accord (le sien, celui d'un proche). Ne pas publier ces photos.
