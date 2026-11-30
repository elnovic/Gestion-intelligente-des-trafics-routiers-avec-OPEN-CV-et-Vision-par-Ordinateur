# Architecture

## Vue d'ensemble

```
Sources (flux 511 HLS/RTSP, vidéos locales)
        │
        ▼
Moteur vision — Python natif (Windows)
  Ingestion ──► Inférence (YOLO26 / OpenVINO, iGPU) ──► Analyse par caméra
                                                         (suivi, mesures, règles)
        │
        ▼
Bus d'événements Redis
        │
        ▼
Services — Docker
  Stockage (PostgreSQL + TimescaleDB) · API (FastAPI, REST + WebSocket)
  Plaques (FastALPR, à la demande) · Interface (React + carte)
```

## Décisions d'architecture

| N° | Décision | Justification |
|---|---|---|
| D1 | Un processus par caméra + un service d'inférence partagé | Isolation des pannes ; regroupement des images pour mieux exploiter l'iGPU |
| D2 | Détection sur l'iGPU Iris Xe, le reste sur le CPU | Les deux travaillent en parallèle |
| D3 | On garde toujours la dernière image (5 à 8 img/s par caméra) | Pas de retard cumulé en cas de surcharge |
| D4 | Bus d'événements Redis | Découplage entre moteur vision et services |
| D5 | PostgreSQL + TimescaleDB | Séries temporelles + requêtes SQL, écritures concurrentes |
| D6 | Lecture de plaques à la demande, sur infraction et si la source est nette | Économie de calcul, minimisation des données (RGPD) |
| D7 | Vie privée dès la conception : floutage avant stockage ; plaques stockées en empreinte HMAC (recherche) + texte chiffré AES-GCM (lecture par rôles autorisés, accès journalisés, purge automatique) | Conformité CNIL / RGPD ; voir [vue 2](conception/02_sequences/README.md) |
| D8 | Moteur vision en natif, services dans Docker | Accès direct de OpenVINO à l'iGPU Intel sous Windows |

## Couche sources

- Interface commune `Source` (`open`, `read`, `close`, `state`, `info`) ; chaque image circule
  dans un objet `Frame` (`camera_id`, `seq`, `t_capture`, `t_source`, `image`).
- Types : `HlsSource`, `RtspSource`, `FileSource`, `WebcamSource`, `YoutubeSource` (option).
- Live : thread de lecture qui ne garde que la dernière image, horodatage à la réception.
  Fichier : lecture séquentielle reproductible, modes `realtime`, `fast`, `stride`.
- Cycle de vie : `CONNECTING → STREAMING ⇄ DEGRADED`, `STREAMING → STALLED → RECONNECTING →
  STREAMING | OFFLINE`, `ENDED` pour les fichiers. Reconnexion avec attente doublée (1 s → 60 s).
- Contrôle qualité de chaque image : image figée, noire, écran « caméra indisponible »,
  changement de résolution, changement brusque de scène. Mesures suspendues en `DEGRADED`.
- Deux résolutions : image réduite (≈ 960 px) pour l'analyse, originale dans un tampon de
  10 s pour les preuves (extrait de 5 s avant / 5 s après un événement).
- Catalogue des caméras en YAML (une fiche par caméra), découverte automatique via les API 511.
- Toutes les évaluations chiffrées se font sur fichiers, pour être reproductibles.

## Périmètre

- Retenu : comptage, densité, vitesse, incidents, infractions, plaques (à la demande),
  multi-caméras, tableau de bord.
- Exclu : feux adaptatifs, commande de vrais feux, ré-identification entre caméras.

## Écarts entre l'architecture cible et la réalisation (version 1)

| Architecture cible | Réalisé | Raison |
|---|---|---|
| PostgreSQL + TimescaleDB | Publication Redis Streams ou JSON Lines ; base SQLite (mode WAL) pour l'interface | une seule application écrit en base (l'interface) ; les moteurs écrivent dans des fichiers séparés, donc pas d'écritures concurrentes |
| API FastAPI + interface React | Interface Flask (pages serveur + JavaScript) | délai du projet ; les données publiées restent les mêmes, une API pourra les lire plus tard |
| Un service d'inférence partagé | Un modèle OpenVINO par processus caméra | plus simple et isolé ; à revoir si le banc de performance montre une saturation de l'Iris Xe |

Le dossier de conception (Word) décrit déjà la version réalisée : décisions D1 à D8, classes et règles.
