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

Chaque exécution enregistre ses résultats dans un nouveau dossier `baseline/results/baseline_orb_<identifiant>/`, sans écraser les résultats précédents. Le journal cumulatif est conservé dans `baseline/results/experiments_log.csv`. Le temps par photo inclut la lecture de l’image jusqu’à la décision, exclut le pré-calcul des références et le passage d’échauffement. Le pré-calcul des descripteurs de référence est effectué une fois au démarrage.

## État du développement

La baseline ORB et les modules communs sont implémentés. Le seuil doit être recalibré sur validation à chaque exécution ; il ne doit jamais être ajusté à partir de test.

Le premier passage mesuré (4 décembre 2026) précède l’ajout des photos sans billet : exactitude de 64,3 % sur les 56 billets de validation et 72,4 % sur les 29 billets de test. Le temps moyen observé était de 3 087,50 ms en validation et 3 264,48 ms en test, avec 194 références pré-calculées. Ces résultats ne représentent donc pas encore l’évaluation avec rejet ; relancer `baseline/run.py` pour produire les mesures à jour. Les temps dépendent de la machine.

## Suivi du projet

- [`OMAR.md`](OMAR.md) : journal des décisions et modifications déjà consignées.
- [`note.md`](note.md) : consignes de contribution et de tenue d’un journal pour les membres du groupe.

## Équipe

Groupe G4 — cinq étudiants.
