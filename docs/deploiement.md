# Mise en ligne de la plateforme (PC + lien public)

Le traitement tourne sur le PC (i7-1355U, Iris Xe, OpenVINO). Un tunnel Cloudflare gratuit
donne une adresse `https://….trycloudflare.com` qui permet d'ouvrir le site depuis un autre
appareil (téléphone, PC d'Armelle ou de Reine, jury). Aucun hébergement payant, aucun port à
ouvrir sur la box.

> Le PC doit rester allumé, ne pas se mettre en veille, et rester connecté à Internet pendant
> la démonstration. Le lien change à chaque lancement : le copier depuis la fenêtre du tunnel.

## 1. Une seule fois

```powershell
cd C:\projets\trafic
git pull
.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # ajoute waitress (serveur web pour Windows)
winget install --id Cloudflare.cloudflared
```
Fermer puis rouvrir PowerShell après l'installation de cloudflared.

**Mot de passe administrateur :** au tout premier lancement, la fenêtre du site affiche
`Compte administrateur créé : admin / …`. Se connecter, puis le changer dans « Mon compte »
(12 caractères au moins). Le site est public : ne pas garder un mot de passe faible, et créer
des comptes **opérateur** (lecture et traitement des alertes, sans envoi de vidéo ni tracé de
zones) pour les autres personnes, dans « Utilisateurs ».

Pendant la démonstration, éviter la mise en veille :
```powershell
powercfg /change standby-timeout-ac 0
```
(À remettre après : `powercfg /change standby-timeout-ac 30`.)

## 2. À chaque fois

```powershell
cd C:\projets\trafic
powershell -ExecutionPolicy Bypass -File .\lancer.ps1
```
- Une fenêtre « site » s'ouvre : la laisser ouverte (la fermer arrête le site).
- La fenêtre de départ affiche une ligne du type
  `https://mots-au-hasard.trycloudflare.com` : c'est le lien à partager.
- `Ctrl+C` dans cette fenêtre coupe le lien public ; le site reste accessible sur le PC à
  http://localhost:5000.

Site seulement sur le PC, sans lien public : `.\lancer.ps1 -Local`.

## 3. Utilisation

1. **Vidéos et caméras → Ajouter une vidéo** : choisir le fichier, lui donner un nom, indiquer
   son origine. Cocher « stabiliser » si elle a été filmée à la main. La vidéo est copiée dans
   `data\clips\<nom>\` (jamais envoyée sur GitHub).
2. **Zones** (page ouverte automatiquement après l'envoi) : si « Proposer les zones
   automatiquement » était coché, le système observe les véhicules pendant 30 s et propose la
   ligne de comptage, le nom des deux sens et les voies (environ une minute). **Vérifier**,
   corriger si besoin (✕ pour supprimer, ⇅ pour échanger les noms des sens), puis
   « Enregistrer ». Le bouton « Proposer automatiquement » relance la proposition. La
   calibration, les zones d'arrêt interdit et la ligne d'arrêt des feux restent à faire à la main.
3. **Diffuser en direct** : la vidéo est lue à vitesse réelle, en boucle, comme une caméra ;
   la page de la caméra montre les détections, les mesures et les alertes.
   **Analyse complète** : toutes les images sont traitées ; la page « Résultats » donne la
   vidéo annotée et le bilan (comptage par sens et par catégorie, événements).
4. **Alertes** : chaque alerte se prend en charge, puis se confirme ou se rejette ; la preuve
   (5 s avant / 5 s après) a les plaques floutées.
5. **Calibration** : nécessaire pour les vitesses, les longueurs de file et l'excès de vitesse.

## 4. Ce qu'il faut savoir

- **Performances :** une diffusion occupe une partie du processeur et de l'Iris Xe. Le banc
  mesuré sur ce PC (journal des essais) a tenu 4 caméras à 7,5 img/s visées ; l'interface et le
  tunnel ajoutent une charge qui **n'a pas encore été mesurée** : à vérifier avec 4 diffusions
  simultanées avant la soutenance (colonne « img/s » du tableau de bord).
- **Les chiffres affichés ne sont pas une mesure de précision.** La précision se mesure en
  comparant au comptage manuel (`python -m vision evaluate`, page « Rapports »).
- **Vie privée :** le lien est public mais protégé par mot de passe ; les vidéos et la base
  restent sur le PC. Les flux publics (TfL) sont analysés, pas rediffusés : ne pas lancer de
  diffusion d'une caméra TfL devant un public extérieur sans l'attribution « Powered by TfL
  Open Data ». Les textes de plaques restent chiffrés et ne s'affichent qu'aux comptes autorisés.
- Prototype de recherche : ce n'est pas un outil de verbalisation.

## 5. En cas de problème

| Symptôme | Cause probable | Solution |
|---|---|---|
| `cloudflared` n'est pas reconnu | PowerShell pas rouvert après l'installation | Fermer, rouvrir, relancer |
| Le lien affiche « 502 Bad Gateway » | La fenêtre du site a été fermée | Relancer `lancer.ps1` |
| « Trop de tentatives » à la connexion | 5 mots de passe faux en 10 min | Attendre 10 min |
| Le traitement passe en « échec » | Voir « journal » dans Traitements | Souvent : modèle OpenVINO absent (étape 3 du guide) |
| Pas d'image en direct | Diffusion non lancée ou arrêtée | Bouton « Diffuser en direct » |
| L'envoi d'une grosse vidéo échoue par le lien public | Limite de Cloudflare sur la taille des envois (environ 100 Mo par requête) | Envoyer depuis le PC (http://localhost:5000) |
