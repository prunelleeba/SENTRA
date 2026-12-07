# SENTRA — Reconnaissance de la valeur d’un billet

Projet de traitement d’images visant à reconnaître la valeur d’un billet de banque à partir d’une photo. Le système devra aussi rejeter les photos qui ne contiennent aucun billet.

## Objectifs

- Reconnaître les valeurs 500, 1 000, 2 000, 5 000 et 10 000.
- Traiter des photos prises dans des conditions variables : rotation, pli, éclairage difficile ou occultation partielle.
- Répondre « billet non reconnu » lorsqu’aucun billet n’est présent ou que la prédiction n’est pas assez fiable.
- Évaluer les résultats avec l’exactitude, les confusions entre valeurs, le rejet des photos sans billet et le temps moyen de traitement.

## Données

Les images sont organisées par classe dans `dataset/` :

```text
dataset/
├── references/
│   ├── 500/
│   ├── 1000/
│   ├── 2000/
│   ├── 5000/
│   └── 10000/
├── validation/
│   ├── 500/ ... 10000/
│   └── aucun/
└── test/
    ├── 500/ ... 10000/
    └── aucun/
```

Le recto et le verso sont des fichiers distincts, mais appartiennent à la même classe de valeur. Pour les photos sans billet, le code accepte `aucun/` (structure actuelle) et `autres/`. Les photos du dataset ne sont pas versionnées sur GitHub : elles sont ignorées par `.gitignore` parce qu’elles sont volumineuses. Chaque membre du groupe doit obtenir les images par le canal convenu et les placer dans la structure ci-dessus. L’étiquette est déduite du nom du dossier ; `dataset/labels.csv` est un manifeste facultatif et doit être actualisé si les fichiers sont renommés ou déplacés.

État actuel du partage :

| Valeur | Références | Validation | Test |
|---:|---:|---:|---:|
| 500 | 43 | 12 | 6 |
| 1 000 | 45 | 13 | 7 |
| 2 000 | 37 | 11 | 5 |
| 5 000 | 38 | 11 | 6 |
| 10 000 | 31 | 9 | 5 |

Les photos sans billet sont réparties entre `validation/aucun` et `test/aucun` (26 et 13 photos).

## Installation et utilisation

Depuis la racine du dépôt, installer les dépendances :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Lancer le calibrage du seuil sur validation, puis les évaluations validation et test :

```bash
python baseline/run.py
```

Analyser une seule photo (après le premier lancement qui crée le fichier de seuil) :

```bash
python baseline/predict.py chemin/vers/photo.jpg
```

Lancer l'interface web reliée au même pipeline ORB :

```bash
python sentra_frontend/app.py
```

Puis ouvrir `http://127.0.0.1:5000/`. Le backend sert le prototype HTML et ses visuels, et expose `POST /api/predict` pour analyser une image téléversée ainsi que `GET /api/health` pour vérifier l'index des références. Il réutilise le dernier seuil calibré dans `baseline/results/`. Les photos illustratives de `sentra_frontend/billets/` sont distinctes des images du dataset, qui restent dans `dataset/`.

Chaque benchmark complet enregistre ses résultats dans un nouveau dossier `baseline/results/baseline_orb_<identifiant>/`, sans écraser les résultats précédents. Le journal cumulatif des benchmarks est conservé dans `baseline/results/experiments_log.csv`. Une reconnaissance ponctuelle n’ajoute pas de dossier, sauf si on demande l’enregistrement de ses aperçus. Le temps par photo inclut la lecture de l’image jusqu’à la décision, exclut le pré-calcul des références et le passage d’échauffement. Le pré-calcul des descripteurs de référence est effectué une fois au démarrage.

## Mode console

En plus de l'interface web, SENTRA peut être utilisé depuis le terminal. Depuis la racine du dépôt, active l'environnement virtuel puis lance le menu :

```bash
source .venv/bin/activate
python sentra_console.py
```

Le menu propose la reconnaissance d'une photo, le benchmark complet validation/test, ou la sortie. Si l'on choisit d'enregistrer les aperçus dans le menu, ils sont placés dans un nouveau dossier `baseline/results/console_recognition_<date>/`. Les mêmes opérations sont disponibles directement :

```bash
# Reconnaître une photo et afficher les résultats des étapes dans le terminal
python sentra_console.py predict "chemin/vers/photo.jpg"

# Enregistrer aussi les aperçus des étapes et un rapport JSON
python sentra_console.py predict "chemin/vers/photo.jpg" --output-dir "resultats/essai-photo"

# Recalibrer le seuil sur validation puis recalculer les métriques validation/test
python sentra_console.py evaluate

# Forcer les valeurs de baseline/config.py
python sentra_console.py evaluate --baseline-config

# Consulter toutes les options
python sentra_console.py --help
python sentra_console.py predict --help
python sentra_console.py evaluate --help
```

La commande `predict` utilise la configuration et le seuil du dernier benchmark complet enregistré lorsqu'ils sont disponibles. Les options, par exemple `--ratio-test 0.70` ou `--rejection-threshold 39`, permettent de remplacer un réglage pour cette prédiction. Sans `--output-dir`, une prédiction seule n'ajoute pas de dossier de résultats. Avec cette option, le dossier demandé reçoit les images intermédiaires et `resultat.json`.

La commande `evaluate` reprend les paramètres du dernier benchmark complet s'il en existe un ; sinon, elle part des valeurs de `baseline/config.py`. L'option `--baseline-config` force les valeurs de ce fichier. Les options `--max-image-side`, `--orb-nfeatures`, `--orb-scale-factor`, `--orb-nlevels`, `--ratio-test`, `--min-matches` et `--ransac-threshold` permettent d'essayer d'autres paramètres. Dans tous les cas, le seuil est recalculé à partir de validation. La commande crée une nouvelle exécution horodatée dans `baseline/results/` et ajoute les lignes validation/test au journal `experiments_log.csv`. Elle ne règle jamais le seuil à partir du test.

Le terminal affiche le résumé chiffré des deux ensembles et le chemin du dossier complet. Ce dossier contient aussi les prédictions photo par photo en CSV, les métriques détaillées, les matrices de confusion et les graphiques du rapport.

L'ancien raccourci `python baseline/predict.py chemin/vers/photo.jpg` reste disponible pour obtenir une prédiction simple. `sentra_console.py predict` affiche en plus les dimensions, les points et descripteurs ORB, les appariements, les inliers/outliers, les scores par dénomination, le seuil et les paramètres utilisés.

## Étapes réellement appliquées

Pour une photo, la baseline suit cette chaîne : lecture de l'image → niveaux de gris et réduction du plus grand côté si nécessaire → détection des points et calcul de leurs descripteurs ORB → appariement avec les références et filtre du ratio de Lowe → vérification géométrique RANSAC → score d'inliers → décision par seuil. Les images de référence suivent la même préparation et leurs descripteurs sont indexés en mémoire pour être comparés aux photos.

Les réglages sont définis dans `baseline/config.py`. La taille maximale de l'image, le nombre de points ORB, les niveaux d'échelle, le ratio de Lowe, le minimum d'appariements et la tolérance RANSAC contrôlent des étapes différentes. En particulier, `ratio_test` (par défaut 0,70) filtre les correspondances ambiguës, `ransac_reprojection_threshold` (5 pixels par défaut) contrôle leur cohérence géométrique, et le seuil de rejet est un nombre d'inliers calibré sur validation. Ce ne sont pas trois seuils interchangeables.

La baseline n'effectue pas d'OCR, ne détecte pas le contour du billet et ne l'authentifie pas. Elle compare des caractéristiques visuelles locales avec les images de référence. Les vues de billets de `sentra_frontend/billets/` sont des illustrations de l'interface, pas les références utilisées par ORB. Une photo importée pour une reconnaissance ponctuelle n'est pas ajoutée au dataset et ne fournit pas, à elle seule, une étiquette vraie pour calculer l'exactitude.

Un benchmark complet conserve notamment `config.json`, `seuil.json`, `metrics.json`, les métriques détaillées par ensemble, les prédictions photo par photo, les figures et `RESUME.md`. Ouvrir l'application web ou reconnaître une photo ne lance pas automatiquement ce benchmark.

## Captures d'écran

Vue de l'application web :

![Tableau de bord SENTRA dans le navigateur](docs/images/sentra-web-interface.png)

Exemple d'une reconnaissance lancée depuis le terminal :

![Résultats détaillés de SENTRA en mode console](docs/images/sentra-console-interface.png)

## État du développement

La baseline ORB et les modules communs sont implémentés. Lors d’un benchmark complet, le seuil est recalibré sur validation ; il ne doit jamais être ajusté à partir de test. Une reconnaissance ponctuelle réutilise le seuil du dernier benchmark complet enregistré.

Le premier passage mesuré (4 décembre 2026) précède l’ajout des photos sans billet : exactitude de 64,3 % sur les 56 billets de validation et 72,4 % sur les 29 billets de test. Il n’incluait donc pas le mécanisme de rejet.

Une exécution enregistrée le 6 décembre 2026 (seuil de 39 inliers) avait obtenu 71,9 % d’exactitude globale sur validation et 66,7 % sur test ; l’exactitude sur billets était de 58,9 % et 58,6 %, et le rejet correct des photos sans billet de 100 % et 84,6 %. Le temps moyen était d’environ 1 056 ms par photo en validation et 1 213 ms en test. Ce réglage avait été retenu après comparaison de ratios sur validation seulement ; ces essais ne constituent pas une recherche exhaustive du meilleur modèle.

L’exécution complète la plus récente enregistrée est `baseline_orb_20261206_105453_046185` (6 décembre 2026). Elle utilise un seuil recalibré de 22 inliers : exactitude globale de 65,9 % en validation et 64,3 % en test ; exactitude sur billets de 58,9 % et 58,6 % ; rejet correct des photos sans billet de 80,8 % et 76,9 %. Elle contient 82 photos de validation et 42 photos de test. Les temps moyens consignés sont d’environ 819 ms et 2 143 ms par photo, respectivement ; ils dépendent de la machine et peuvent varier fortement. Les résultats de cette exécution se trouvent dans `baseline/results/baseline_orb_20261206_105453_046185/`.

## Suivi du projet

- [`OMAR.md`](OMAR.md) : journal des décisions et modifications déjà consignées.
- [`note.md`](note.md) : consignes de contribution et de tenue d’un journal pour les membres du groupe.

## Équipe

Groupe G4 — cinq étudiants.
