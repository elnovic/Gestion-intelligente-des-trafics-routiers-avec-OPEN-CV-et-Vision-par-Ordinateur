# Résultats d'évaluation

Chaque exécution de `python -m vision evaluate --split ...` crée un dossier
`<split>_<date>/` contenant `rapport.md` et `rapport.json`. **Seuls ces deux fichiers
sont versionnés** (les sorties intermédiaires sont ignorées par Git).

Règles :
- `reglage` : autant de passages que nécessaire pour régler les seuils ;
- `test` : une seule mesure finale, après avoir figé les réglages (noter le commit) ;
- ne jamais retoucher un réglage après avoir regardé les résultats de `test`.

Aucun résultat sur données réelles n'a encore été produit.
