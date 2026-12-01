# Guide pas à pas sur ton PC (Windows, PowerShell)

Chaque étape se termine par une **vérification chiffrée**. Si elle échoue, copie le message
d'erreur complet et envoie-le : on corrige avant de passer à la suite.

Toutes les commandes se lancent dans PowerShell, **depuis la racine du dépôt**
(`C:\projets\trafic`), avec l'environnement Python activé (`(.venv)` au début de la ligne).

---

## Étape 0 — Installer les outils (une seule fois)

```powershell
winget install Git.Git
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

Puis **ferme et rouvre PowerShell**. Mets aussi à jour le pilote graphique Intel avec
« Intel Driver & Support Assistant » : sans lui, OpenVINO ne voit pas l'Iris Xe.

Python 3.12 et non 3.14 : plusieurs bibliothèques (OpenVINO, onnxruntime) n'ont pas toujours
de version pour la toute dernière version de Python.

**Vérification :** `git --version`, `py -3.12 --version` et `ffmpeg -version` affichent chacun une version.

## Étape 1 — Récupérer le code et installer

```powershell
mkdir C:\projets -Force ; cd C:\projets
git clone https://github.com/elnovic/Gestion-intelligente-des-trafics-routiers-avec-OPEN-CV-et-Vision-par-Ordinateur.git trafic
cd trafic
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell refuse d'activer l'environnement :
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis relancer la commande `Activate.ps1`.

Si tu avais déjà cloné le dépôt : `git checkout main ; git pull`, puis relance `pip install -r requirements.txt`.

**Vérification :**
```powershell
python -m pytest -m "not slow"
python -c "import openvino as ov; print(ov.Core().available_devices)"
```
Critère : `37 passed` et une liste qui contient `'GPU'` (l'Iris Xe). Si `'GPU'` manque,
c'est le pilote Intel : le système marchera sur le processeur, mais plus lentement.

## Étape 2 — Clé de chiffrement des plaques (une seule fois)

```powershell
python -m vision genkey
setx TRAFIC_PLATE_KEY "<la valeur affichée après TRAFIC_PLATE_KEY=>"
```
Ferme et rouvre PowerShell, puis réactive `.venv`. Garde cette clé dans un gestionnaire de
mots de passe. Elle ne va **jamais** dans Git : sans elle, les plaques déjà chiffrées sont perdues.

**Vérification :** `echo $env:TRAFIC_PLATE_KEY` affiche une chaîne de 44 caractères.

## Étape 3 — YOLO26 + OpenVINO (premier vrai test de détection)

```powershell
python -m vision export --model yolo26n.pt
```
Ultralytics télécharge `yolo26n.pt`, puis le dossier `yolo26n_640_openvino_model\` est créé (un dossier par taille
d'entrée : le modèle exporté a une taille fixe). Vérifié sur le PC cible le 30/11 : inférence sur `GPU.0`.

**Vérification :** le dossier existe. Si l'export échoue, envoie le message complet.
Cette étape n'a jamais pu être exécutée de mon côté : c'est elle qui valide l'intégration.

## Étape 3 bis — Premier clip réel (Pexels n° 16922592)

Voie rapide sous viaduc, 31 s, 4K vertical, **filmée à la main** : le cadrage dérive
jusqu'à 255 px. Il faut d'abord la stabiliser (prétraitement à signaler dans le manifeste).

```powershell
mkdir data\clips\pexels_16922592 -Force
Move-Item "$HOME\Downloads\16922592_2160_3840_30fps.mp4" data\clips\pexels_16922592\pexels_16922592.mp4
python -m vision stabilize --input data\clips\pexels_16922592\pexels_16922592.mp4
```
**Vérification :** « mouvement résiduel : moyenne ≈ 2 px ». Mesuré le 30/11 sur ce clip :
2,2 px en moyenne, 11,5 px au maximum (image de 1080 px de large), aucune image non recalée.

Puis le moteur avec YOLO26, en affichant le résultat :
```powershell
python tools\draw_zones.py --config configs\cameras\pexels_16922592.yaml
python -m vision run configs\cameras\pexels_16922592.yaml --single --show --annotate data\verif_pexels.mp4
```
`draw_zones` sert à vérifier (et corriger si besoin, puis `s`) les 3 voies et la ligne C1
préparées dans la fiche. Pas de calibration sur ce clip (longueur des tirets inconnue) :
pas de vitesse en km/h.

**Vérification :** chaque véhicule garde le même numéro en traversant l'image, et aucun
véhicule n'est compté « approche » (ils s'éloignent tous). Puis le comptage manuel de
référence :
```powershell
python tools\annotate_counts.py --config configs\cameras\pexels_16922592.yaml --video data\clips\pexels_16922592\pexels_16922592_stab.mp4 --line C1 --annotateur Elnovic
```

Les fenêtres sont réduites automatiquement pour tenir à l'écran (80 % de sa hauteur réelle,
mise à l'échelle Windows neutralisée) et placées en haut à gauche ; les clics restent dans les
coordonnées d'analyse. Pour forcer une taille : `$env:TRAFIC_ECRAN_HAUTEUR = "700"`.

## Étape 4 — Trouver des caméras 511 et enregistrer des clips réels

1. Crée une clé développeur gratuite sur au moins deux portails (Wisconsin 511wi.gov,
   Géorgie 511ga.org, New York 511ny.org), rubrique « Developers / API ».
2. Liste les caméras avec flux vidéo et crée leurs fiches de départ :
   ```powershell
   python -m vision discover --portal wi --key <TA_CLE> --limit 30 --write configs\cameras
   ```
   Choisis **6 à 10 caméras variées** (autoroute, carrefour avec feu visible, angles
   différents). Supprime les fiches des caméras non retenues.
3. Enregistre (clips de 10 min, sans réencodage, convertis en .mp4) :
   ```powershell
   python -m vision collect --camera-id <id_de_la_fiche> --uri "<VideoUrl .m3u8>" --duration 1800
   ```
   Couvre les conditions : heure de pointe, jour calme, **nuit**, **pluie**. Pour planifier
   (ex. tous les jours à 22 h) : Planificateur de tâches Windows, action
   `C:\projets\trafic\.venv\Scripts\python.exe`, arguments
   `-m vision collect --camera-id ... --uri ... --duration 1800`, dossier de départ
   `C:\projets\trafic`.
   Les vidéos libres de droits (Pexels, Pixabay) sont aussi acceptées : place-les dans
   `data\clips\<camera_id>\` et ajoute-les au catalogue à la main.
4. Ouvre `data\clips\catalogue.csv` dans Excel et remplis `meteo` et `camera_bougee` pour
   chaque clip, en le regardant.

**Vérification :** au moins 2 heures de clips, sur au moins 5 caméras, dont au moins
30 min de nuit.

## Étape 4 bis — Caméras de Londres (TfL JamCams), accessibles hors des États-Unis

Le site 511WI bloque les connexions hors des États-Unis ; 511NY et 511GA s'ouvrent mais
demandent une clé (approbation par e-mail). Les caméras de Londres sont en open data :
extraits d'environ 10 s (352×288, 25 img/s) renouvelés toutes les quelques minutes
(vérifié le 30/11 : extrait modifié 6 min avant le téléchargement).

```powershell
python -m vision tfl list --search "rd"              # liste des caméras disponibles
python -m vision tfl collect --cameras "00001.07450,00001.02151" --every 300 --rounds 12   # guillemets obligatoires
python tools\mosaic.py                               # une vignette par caméra pour trier les vues
```
Un passage toutes les 5 min pendant 1 h : 12 extraits par caméra, rangés dans
`data\clips\tfl_<id>\` et ajoutés au catalogue ; une fiche caméra de départ est créée dans
`configs\cameras\`. Mention obligatoire dans le mémoire : « Powered by TfL Open Data ».

## Étape 5 — Configurer chaque caméra sur ses vraies images

Pour chaque caméra retenue :
```powershell
python tools\draw_zones.py --config configs\cameras\<id>.yaml --source data\clips\<id>\<un_clip>.mp4
python tools\calibrate.py  --config configs\cameras\<id>.yaml --source data\clips\<id>\<un_clip>.mp4
python -m vision validate configs\cameras\<id>.yaml
```
Dans `draw_zones` : une voie par sens au minimum (polygone + sens normal + limite de vitesse
réelle de la route), une ligne de comptage en travers de la route, les zones d'arrêt interdit
s'il y en a, et un feu seulement s'il est **visible** à l'image.

Dans `calibrate` : mesure les distances réelles avec l'outil « Mesurer la distance » de
Google Earth ou Google Maps (vue satellite de l'emplacement de la caméra). Utilise 4 à 6 points
de calibration et **au moins 2 points de contrôle** (touche `k`).

**Vérification :** erreur moyenne aux points de contrôle ≤ 0,5 m, et vue de dessus avec des
voies droites et parallèles. Note l'erreur obtenue : elle va dans le mémoire.

## Étape 6 — Premier passage du moteur sur un clip réel

```powershell
python -m vision run configs\cameras\<id>.yaml --single --show --annotate data\verif_<id>.mp4
```
(Dans la fiche, mets `source.uri` sur un clip et `source.mode: fast`.)

**Vérification visuelle :** les véhicules sont encadrés avec un identifiant stable, les
vitesses affichées sont plausibles, et le compteur de la ligne augmente.
**Vérification chiffrée :** à l'étape 7, sur le clip de réglage.

Puis l'interface : `powershell -ExecutionPolicy Bypass -File .\lancer.ps1 -Local`, et ouvre
http://localhost:5000. Le mot de passe `admin` est affiché dans la fenêtre du site au premier
lancement. Depuis le site, on peut ajouter une vidéo de son choix, tracer les zones à la souris,
lancer une diffusion en direct ou une analyse complète et voir les détections. Pour un lien
public https (démonstration depuis un autre appareil) : [deploiement.md](deploiement.md).

## Étape 7 — Vérités terrain réelles (le cœur de l'évaluation)

Le protocole complet est dans [protocole_donnees_reelles.md](protocole_donnees_reelles.md).
Ordre conseillé, du plus rapide au plus long :

1. **Comptage manuel** : au moins 10 min par clip annoté.
   ```powershell
   python tools\annotate_counts.py --config configs\cameras\<id>.yaml --video <clip>.mp4 --line C1 --fin 600 --annotateur Elnovic
   ```
2. **Vitesses de référence** : au moins 30 véhicules par caméra calibrée.
   ```powershell
   python tools\annotate_speed.py --video <clip>.mp4 --distance 36.58
   ```
3. **Événements** : regarde les clips et note les vrais incidents ou infractions dans
   `<clip>_evenements.csv` (modèle : `modeles\evenements_exemple.csv`). Un fichier **vide
   (seulement l'en-tête)** veut dire « aucun événement » : il permet de mesurer les fausses alertes.
4. **Détection / suivi** : CVAT (`docker compose up` selon la documentation CVAT), 300 à 500
   images de jour et de nuit, exportées au format **MOT 1.1**.

## Étape 8 — Manifeste et découpage par caméra

```powershell
python -m vision manifest init
```
Ouvre `data\manifeste.csv` dans Excel et remplis `split` (`reglage` ou `test` : **une caméra
entière d'un seul côté**), `condition`, `meteo` et les colonnes `gt_*` (chemins vers les
fichiers de l'étape 7). Modèle : `modeles\manifeste_exemple.csv`. Puis :
```powershell
python -m vision manifest check
```
**Vérification :** « Manifeste valide », avec au moins 2 caméras en `reglage` et 3 en `test`.

## Étape 9 — Réglage, puis mesure finale

```powershell
python -m vision evaluate --split reglage
```
Lis `resultats\reglage_*\rapport.md`, ajuste les seuils dans les fiches caméras (section
`rules`), puis relance. Quand les réglages sont figés : `git commit`, puis **une seule fois** :
```powershell
python -m vision evaluate --split test
python -m vision bench --config configs\cameras\<id>.yaml --cameras 4 --seconds 300 --backend yolo
```
Le banc dure 5 minutes : on mesure sur la durée, car le processeur d'un portable ralentit en chauffant.

## Étape 10 — Plaques

Télécharge un jeu de plaques françaises sur Roboflow Universe (vérifie la licence), et
saisis le texte de 300 à 500 plaques dans `data\plaques\plaques.csv` (modèle dans `modeles\`).
```powershell
python tools\eval_plates.py --images data\plaques\images --labels data\plaques\plaques.csv
```

## Envoyer les résultats sur GitHub

```powershell
git checkout -b resultats/<date>
git add resultats configs calibrations
git commit -m "Résultats <split> du <date>"
git push -u origin resultats/<date>
```
Les vidéos et les données (`data\`) ne partent **jamais** sur GitHub : `.gitignore` les
exclut. Les calibrations peuvent être versionnées : retire la ligne `calibrations/*/` de
`.gitignore` si l'équipe veut les partager.
