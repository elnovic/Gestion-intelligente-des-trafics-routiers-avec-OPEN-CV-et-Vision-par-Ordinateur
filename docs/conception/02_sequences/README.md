# Vue 2 — Descriptions détaillées et diagrammes de séquence

Trois cas d'utilisation centraux sont détaillés ici. Les diagrammes sont écrits en Mermaid :
GitHub les affiche directement, et on peut les exporter en image sur https://mermaid.live.

1. [UC13 — Analyser un flux vidéo](#uc13--analyser-un-flux-vidéo) (automatique)
2. [UC3 — Traiter une alerte](#uc3--traiter-une-alerte) (opérateur)
3. [UC8 — Calibrer une caméra](#uc8--calibrer-une-caméra) (administrateur)

---

## UC13 — Analyser un flux vidéo

| Rubrique | Contenu |
|---|---|
| Acteur principal | Source vidéo (acteur système) |
| Déclencheur | Démarrage du moteur vision pour une caméra active (`enabled: true`) |
| Préconditions | Caméra déclarée dans le catalogue ; calibration et zones définies ; service d'inférence démarré |
| Postconditions | Mesures agrégées enregistrées chaque seconde ; événements (incidents, infractions) publiés avec leurs preuves |
| Inclut | UC14 Détecter et suivre, UC15 Mesurer, UC16 Détecter les incidents, UC17 Détecter les infractions |
| Extension | UC18 Lire la plaque, si une infraction est détectée **et** que la source est assez nette |

**Scénario nominal**

1. Le `CameraWorker` lit la dernière image disponible de la source (5 à 8 images/s).
2. Le `QualityChecker` vérifie l'image (figée, noire, écran « indisponible », changement de scène).
3. L'image réduite est envoyée au `InferenceService`, qui renvoie les détections (YOLO26, OpenVINO sur l'iGPU).
4. Le `Tracker` (ByteTrack) associe les détections aux véhicules déjà suivis.
5. La `Calibration` projette le point de contact de chaque véhicule au sol, en mètres (homographie).
6. Le module `Analytics` met à jour comptages, occupation, files d'attente et vitesses.
7. Le `RuleEngine` évalue les trajectoires : arrêt prolongé, contresens, excès de vitesse, arrêt interdit.
8. Chaque seconde, les mesures agrégées sont publiées sur le bus, puis enregistrées.
9. En cas d'infraction, l'extrait vidéo est tiré du tampon (5 s avant, 5 s après), flouté, puis
   l'événement est publié. La lecture de plaque n'est demandée que si la source est assez nette.

**Scénarios alternatifs**

| Réf. | Condition | Comportement |
|---|---|---|
| A1 | Image dégradée (étape 2) | Pas d'inférence ; mesures marquées « non valides » ; état `DEGRADED` publié |
| A2 | Plus aucune image | Passage en `STALLED` puis `RECONNECTING` (attente doublée de 1 s à 60 s), puis `OFFLINE` et alerte |
| A3 | Changement brusque de scène (caméra déplacée) | Mesures et règles suspendues ; événement « recalibration nécessaire » pour l'administrateur |
| A4 | Inférence surchargée | Les images en attente sont abandonnées au profit de la plus récente ; le taux d'images perdues est mesuré |
| A5 | Plaque illisible ou source trop floue | L'infraction est publiée sans plaque, avec le statut `plaque_non_lue` |

**Exigences liées** : latence image → événement < 2 s (hors retard HLS) ; aucune image non floutée stockée.

```mermaid
sequenceDiagram
    autonumber
    participant S as Source vidéo
    participant W as CameraWorker
    participant Q as QualityChecker
    participant I as InferenceService
    participant T as Tracker + Calibration
    participant A as Analytics
    participant R as RuleEngine
    participant E as EvidenceBuffer + Privacy
    participant P as PlateService
    participant B as Bus Redis
    participant D as Stockage

    loop Chaque image (5 à 8 img/s)
        S->>W: dernière image disponible
        W->>E: copie pleine résolution (tampon 10 s)
        W->>Q: vérifier(image)
        alt Image dégradée
            Q-->>W: DEGRADED
            W->>B: état caméra + mesures « non valides »
        else Image valide
            Q-->>W: OK
            W->>I: détecter(image réduite)
            I-->>W: détections (boîtes, classes, scores)
            W->>T: mettre à jour(détections, t)
            T-->>W: pistes + positions au sol (m)
            W->>A: mettre à jour(pistes)
            W->>R: évaluer(pistes)
            opt Infraction ou incident détecté
                R->>E: extrait(t - 5 s, t + 5 s)
                E-->>R: extrait flouté + vignette
                opt Infraction et source assez nette
                    R->>P: lire plaque(recadrage pleine résolution)
                    P-->>R: texte + confiance
                end
                R->>B: publier événement
                B->>D: enregistrer événement
            end
        end
    end
    loop Chaque seconde
        A->>B: publier mesures agrégées
        B->>D: enregistrer metrics_1s
    end
```

---

## UC3 — Traiter une alerte

| Rubrique | Contenu |
|---|---|
| Acteur principal | Opérateur de trafic (ou Administrateur, qui hérite de ses droits) |
| Déclencheur | Un nouvel événement arrive sur le tableau de bord (WebSocket) |
| Préconditions | Opérateur authentifié ; événement au statut `NOUVEAU` |
| Postconditions | Événement `CONFIRMÉ` ou `REJETÉ`, avec l'auteur, l'heure et le commentaire dans le journal d'audit |
| Inclut | UC4 Consulter les preuves |

**Scénario nominal**

1. L'API pousse le nouvel événement au tableau de bord ; une notification s'affiche.
2. L'opérateur ouvre l'alerte ; l'événement passe à `EN_COURS` (verrouillé pour cet opérateur).
3. L'interface affiche l'extrait flouté, la vignette, la caméra, l'heure, le type et la vitesse.
4. Pour une infraction avec plaque lue, l'opérateur peut afficher la plaque ; l'accès est journalisé.
5. L'opérateur confirme ou rejette l'alerte, avec un commentaire facultatif.
6. L'API enregistre la décision et le journal d'audit, puis diffuse le nouveau statut aux autres opérateurs.

**Scénarios alternatifs**

| Réf. | Condition | Comportement |
|---|---|---|
| A1 | Alerte déjà prise par un autre opérateur | Ouverture en lecture seule |
| A2 | Opérateur inactif pendant plus de 15 min | Verrou libéré, retour à `NOUVEAU` |
| A3 | Alerte rejetée (faux positif) | Marquée comme faux positif : sert à mesurer la précision réelle du système |
| A4 | Preuve expirée (durée de conservation dépassée) | Message « preuve supprimée » ; seule la décision reste |

```mermaid
sequenceDiagram
    autonumber
    actor O as Opérateur
    participant UI as Interface (React)
    participant API as API (FastAPI)
    participant D as Stockage
    participant F as Stockage des preuves

    API-)UI: nouvel événement (WebSocket)
    UI-->>O: notification
    O->>UI: ouvrir l'alerte
    UI->>API: POST /events/{id}/claim
    API->>D: statut = EN_COURS, verrou = opérateur
    alt Déjà verrouillée par un autre
        API-->>UI: 409 — lecture seule
    else Verrou obtenu
        API-->>UI: détail de l'événement
        UI->>API: GET /events/{id}/evidence
        API->>F: lien temporaire vers l'extrait flouté
        API-->>UI: URL signée (expire en 10 min)
        UI-->>O: extrait vidéo + vignette + métadonnées
        opt Afficher la plaque
            O->>UI: afficher la plaque
            UI->>API: GET /events/{id}/plate
            API->>D: journal d'audit (qui, quand)
            API-->>UI: plaque déchiffrée
        end
        O->>UI: confirmer / rejeter (+ commentaire)
        UI->>API: POST /events/{id}/decision
        API->>D: statut, décision, journal d'audit
        API-)UI: nouveau statut diffusé à tous les opérateurs
    end
```

---

## UC8 — Calibrer une caméra

| Rubrique | Contenu |
|---|---|
| Acteur principal | Administrateur |
| Déclencheur | Ajout d'une caméra, ou événement « recalibration nécessaire » (UC13, A3) |
| Préconditions | Administrateur authentifié ; caméra déclarée ; au moins une image récente disponible |
| Postconditions | Nouvelle version de calibration enregistrée et appliquée par le moteur vision sans redémarrage |

**Scénario nominal**

1. L'administrateur choisit la caméra ; l'interface affiche une image récente.
2. Il place au moins 4 points sur la chaussée (coins d'un rectangle au sol) et saisit leurs
   coordonnées réelles en mètres. Aides proposées : largeur de voie (3,5 à 3,7 m), tirets de
   marquage (10 pieds de trait et 30 pieds d'intervalle sur les autoroutes américaines).
3. L'API calcule l'homographie et l'erreur de reprojection.
4. L'interface affiche l'erreur et une vue de dessus de la route redressée, pour contrôle visuel.
5. L'administrateur valide ; la calibration est enregistrée avec un numéro de version.
6. Un message `config.updated` est publié ; le `CameraWorker` recharge la calibration à chaud.

**Scénarios alternatifs**

| Réf. | Condition | Comportement |
|---|---|---|
| A1 | Points mal placés ou alignés | Calcul refusé, message explicatif |
| A2 | Erreur de reprojection > 0,5 m | Avertissement ; ajout de points demandé (validation possible en connaissance de cause) |
| A3 | Calibration ratée après validation | Retour à la version précédente en un clic |

```mermaid
sequenceDiagram
    autonumber
    actor Ad as Administrateur
    participant UI as Interface (React)
    participant API as API (FastAPI)
    participant C as CalibrationService
    participant D as Stockage
    participant B as Bus Redis
    participant W as CameraWorker

    Ad->>UI: choisir la caméra
    UI->>API: GET /cameras/{id}/snapshot
    API-->>UI: image récente
    Ad->>UI: placer ≥ 4 points + saisir les distances réelles
    UI->>API: POST /cameras/{id}/calibration/preview
    API->>C: calculer homographie(points image, points sol)
    alt Points invalides
        C-->>API: erreur (points alignés ou insuffisants)
        API-->>UI: 422 + explication
    else Calcul réussi
        C-->>API: matrice H, erreur de reprojection, vue de dessus
        API-->>UI: aperçu + erreur (m)
        Ad->>UI: valider
        UI->>API: POST /cameras/{id}/calibration
        API->>D: enregistrer version n+1
        API->>B: publier config.updated(camera_id)
        B-)W: config.updated
        W->>D: charger calibration v n+1
        W-->>B: calibration appliquée
    end
```

---

## Décision ajustée par cette vue

**D7 (vie privée) précisée** : une empreinte HMAC ne peut pas être relue, or l'opérateur doit voir
la plaque d'une infraction confirmée. Chaque plaque est donc stockée **deux fois** :
une empreinte HMAC pour rechercher et dédoublonner, et le texte **chiffré** (AES-GCM), lisible
seulement par les rôles autorisés, avec journalisation de chaque accès et suppression
automatique à la fin de la durée de conservation.
