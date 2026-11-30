# Gestion intelligente des trafics routiers avec OpenCV et vision par ordinateur

Plateforme multi-caméras d'analyse du trafic routier, qui fonctionne sur un PC sans GPU dédié
(Intel Core i7 + carte graphique intégrée Iris Xe, via OpenVINO).

**Fonctionnalités visées** : détection et suivi des véhicules, comptage, densité, vitesse,
détection d'incidents (arrêt prolongé, congestion anormale, contresens), détection d'infractions
(excès de vitesse, contresens, arrêt interdit) et lecture de plaques à la demande, avec un
tableau de bord temps réel.

**Sources** : flux publics en direct (portails 511, en HLS) et vidéos locales, dans le même système.

## État du projet

| Phase | État |
|---|---|
| Cadrage | Fait |
| Données (stratégie : modèles pré-entraînés + petits jeux d'évaluation) | Fait |
| Architecture | Fait, voir [docs/architecture.md](docs/architecture.md) |
| Conception UML | En cours, voir [docs/conception](docs/conception) |
| Développement | À venir |

## Organisation du dépôt

```
docs/
  architecture.md          décisions d'architecture et couche sources
  conception/              diagrammes UML
    01_cas_utilisation/    diagramme de cas d'utilisation
    02_sequences/          descriptions détaillées + diagrammes de séquence
experiments/
  bench_detecteurs.py      banc d'essai YOLO26 : PyTorch vs OpenVINO (CPU / iGPU)
prototype/                 prototype de validation (étape 1), conservé comme référence
```

L'arborescence définitive du code (`vision/`, `services/`, `frontend/`, `configs/`) sera créée
au début du développement.

## Démarrage rapide

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate sous Linux)
pip install ultralytics openvino
python experiments/bench_detecteurs.py --source ma_video_de_trafic.mp4
```

Le prototype a son propre mode d'emploi : [prototype/README.md](prototype/README.md).
