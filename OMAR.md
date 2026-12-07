# Journal du projet SENTRA — reconnaissance de billets

Ce document consigne les ajouts au projet, les précisions données par le groupe et les décisions prises. Il sera complété au fur et à mesure et pourra servir de base au rapport final.

## Objectif du projet

À partir d’une photo, le système doit reconnaître la valeur d’un billet photographié dans des conditions difficiles (billet plié, tourné, mal éclairé ou partiellement caché). Si aucun billet n’est présent, il doit répondre « billet non reconnu ».

Le travail demandé prévoit un jeu de photos, un système de reconnaissance avec rejet des images sans billet, puis une évaluation comprenant l’exactitude, les confusions entre valeurs, le rejet correct des photos sans billet et le temps moyen de traitement.

## Structure actuelle du dataset

```text
dataset/
├── labels.csv
├── references/
│   ├── 500/
│   ├── 1000/
│   ├── 2000/
│   ├── 5000/
│   └── 10000/
├── validation/
│   ├── 500/
│   ├── 1000/
│   ├── 2000/
│   ├── 5000/
│   ├── 10000/
│   └── aucun/
└── test/
    ├── 500/
    ├── 1000/
    ├── 2000/
    ├── 5000/
    ├── 10000/
    └── aucun/
```

### Comptage observé le 4 décembre 2026

| Valeur | Images actuellement dans `references` |
|---:|---:|
| 500 | 61 |
| 1 000 | 65 |
| 2 000 | 53 |
| 5 000 | 55 |
| 10 000 | 45 |
| **Total** | **279** |

Les dossiers `validation` et `test` ne contenaient pas encore d’images lors de ce comptage. Aucun exemple sans billet n’avait encore été ajouté dans `validation/aucun` ou `test/aucun`.

## Précisions apportées par le groupe

- Les photos montrent une face du billet où la valeur est inscrite.
- Le projet ne traite pas le recto et le verso comme des classes de valeurs différentes : les deux faces peuvent servir à reconnaître la même valeur.
- Deux fichiers peuvent partager le même numéro dans leur nom et avoir des suffixes différents (`recto` ou `verso`). Ce sont des fichiers distincts et les images des deux faces diffèrent.
- La distinction recto/verso dans les noms de fichiers ne définit donc pas la classe de prédiction ; la classe est la valeur du billet.

## Décisions prises

- Conserver des dossiers par valeur afin que les images soient organisées par classe.
- Garder `references`, `validation` et `test` comme ensembles distincts.
- Prévoir des exemples `aucun` dans `validation` et `test`, car ils servent à régler puis mesurer le rejet des photos sans billet. Il n’est pas nécessaire d’avoir `references/aucun`.
- Répartir aléatoirement les photos de chaque valeur selon environ 70 % références, 20 % validation et 10 % test.
- Traiter chaque photo comme un fichier indépendant pour ce partage ; recto et verso restent dans la même classe de valeur, sans constituer des classes distinctes.
- Générer `dataset/labels.csv` avec les chemins relatifs des images et leur valeur.

## Split effectué le 4 décembre 2026

Les 279 images qui se trouvaient dans `references` ont été réparties aléatoirement par valeur, avec une graine fixe (`20261204`) pour rendre le tirage reproductible. Les proportions sont arrondies à l’image la plus proche ; le reste demeure dans `references`.

| Valeur | Références | Validation | Test | Total |
|---:|---:|---:|---:|---:|
| 500 | 43 | 12 | 6 | 61 |
| 1 000 | 45 | 13 | 7 | 65 |
| 2 000 | 37 | 11 | 5 | 53 |
| 5 000 | 38 | 11 | 6 | 55 |
| 10 000 | 31 | 9 | 5 | 45 |
| **Total** | **194** | **56** | **29** | **279** |

`dataset/labels.csv` a été rempli avec une ligne par image et les colonnes `image_path,label`. Les dossiers `validation/aucun` et `test/aucun` sont toujours vides : les photos sans billet restent à ajouter.

Le tirage a été fait fichier par fichier, sans regrouper automatiquement les noms partageant un numéro. Des photos recto/verso du même numéro peuvent donc se retrouver dans des ensembles différents ; ce point devra être gardé à l’esprit lors de l’interprétation des résultats.

## À compléter

- Ajouter les photos sans billet aux ensembles de validation et de test.
- Compléter ce journal avec la baseline retenue, les paramètres, les résultats et les décisions prises pendant le développement.

## Documentation du dépôt ajoutée le 4 décembre 2026

- Création de `README.md` pour présenter l’objectif, les classes, l’organisation des données, l’état du projet et les journaux du groupe.
- Création de `note.md` pour les consignes de contribution. Première consigne : chaque membre crée à la racine un journal Markdown à son prénom, sur le modèle de `OMAR.md`, et y note ses modifications et décisions.
- Création de `.gitignore` avec des règles qui excluent les formats d’images du dataset afin que les photos volumineuses ne soient pas poussées sur GitHub. Le manifeste léger `dataset/labels.csv` reste conservé.

## Baseline et socle commun — 4 décembre 2026

À partir de la proposition fournie par Claude, la phase 1 a été réalisée sans modifier, déplacer ou renommer les images :

- Ajout de `commun/data_utils.py` pour parcourir les dossiers, déduire les étiquettes des noms de classe et reconnaître `aucun`/`autres` comme classe sans billet. `conditions.csv` est facultatif.
- Ajout de `commun/calibrate_threshold.py`, `commun/evaluate.py` et `commun/plots.py` pour calibrer le seuil sur validation, calculer les mesures et sauvegarder les tableaux et figures.
- Ajout de `baseline/config.py`, `baseline/pipeline.py`, `baseline/run.py` et `baseline/predict.py` pour la baseline ORB : niveaux de gris, redimensionnement, matching Hamming avec ratio test, homographie RANSAC et décision par maximum d’inliers.
- Ajout du notebook modèle `baseline/notebooks/00_modele_experience.ipynb` et de `requirements.txt`.
- Mise à jour de `README.md` avec les commandes d’installation et d’exécution, les mesures observées et les limites actuelles.
- Les résultats de l’exécution sont dans `baseline/results/baseline_orb/`. Le CSV commun est `baseline/results/experiments_log.csv`.

### Vérifications et mesures

- Compilation Python et validation JSON du notebook réussies.
- Essai rapide de bout en bout sur une photo de validation réussi.
- Exécution complète réalisée sur les 56 photos de validation et les 29 photos de test, avec 194 images de référence pré-calculées.
- Exactitude observée : 64,3 % sur validation ; 72,4 % sur test.
- Temps moyen observé : 3 087,50 ms par photo sur validation ; 3 264,48 ms sur test (dépend du matériel).
- Aucun seuil de rejet n’a été calibré : les dossiers `validation/aucun` et `test/aucun` sont vides. Le taux de rejet correct n’est donc pas mesurable. Aucun résultat de rejet n’a été inventé.

La phase 2 de création des dossiers membres et de comparaison des systèmes n’a pas été lancée.

## Ajout et partage des photos sans billet — 5 décembre 2026

- Le groupe a ajouté 39 photos sans billet dans `dataset/test/aucun/` (le dossier présent s’appelle `aucun`, pas `autres`).
- Répartition aléatoire reproductible avec la graine `20261205`, selon le rapport validation:test de 2:1 : 26 images déplacées vers `dataset/validation/aucun/`, 13 laissées dans `dataset/test/aucun/`.
- Aucun fichier image n’a été renommé, supprimé ou modifié ; seuls les 26 fichiers déplacés ont changé de dossier.
- `dataset/labels.csv` contient maintenant 318 lignes d’images (279 billets et 39 sans billet). Les lignes négatives portent l’étiquette `aucun`, normalisée par le code en classe `autres` pour l’évaluation.
- La baseline n’a pas été relancée après cet ajout. Les mesures dans `baseline/results/baseline_orb/` correspondent encore au passage du 4 décembre sans images négatives ; Omar doit lancer lui-même le script pour obtenir les résultats mis à jour.

## Organisation du travail en équipe clarifiée — 5 décembre 2026

- `commun/` reste partagé et ne doit être ni renommé ni copié dans les dossiers individuels.
- Chaque membre crée un journal Markdown à son prénom sur le modèle d’`OMAR.md`. `note.md` est le guide du groupe et ne doit pas être renommé.
- Le groupe examinera les résultats à jour de la baseline avant de commencer les variantes individuelles. Ensuite, chaque membre travaillera dans sa copie du code de `baseline/` et conservera `commun/` partagé.
- Le notebook est un carnet d’expériences ; le prétraitement exécuté reste défini dans `baseline/pipeline.py`.
- `note.md` demande maintenant à chaque membre de créer sa branche Git `travail/prenom` avant les modifications.
- Les données seront transmises par Omar en archive ZIP sur WhatsApp. Chaque membre doit la décompresser localement et placer les images dans la structure existante sans renommer, modifier ou repartager les fichiers ; `/dataset/` reste ignoré par Git.

## Conservation des résultats par exécution — 5 décembre 2026

- Une question du groupe a identifié le risque d’écrasement des métriques après chaque lancement.
- `baseline/run.py` crée maintenant un dossier horodaté distinct pour chaque exécution, par exemple `baseline/results/baseline_orb_<identifiant>/`.
- `experiments_log.csv` continue d’accumuler les mesures et le champ `nom` inclut désormais l’identifiant d’exécution pour relier les lignes validation/test au bon dossier.
- Le notebook modèle crée lui aussi un dossier distinct par exécution. `baseline/predict.py` charge le seuil du dossier d’exécution le plus récent.
- Ces changements de sauvegarde ont été écrits sans lancer de script ; ils n’ont pas encore été vérifiés par une exécution du projet.

## Première interprétation des métriques et correction de figure — 7 décembre 2026

Lecture des résultats enregistrés pour le dataset avec photos sans billet (82 images validation, 42 test ; seuil 100 inliers) :

- Validation : 53/82 prédictions correctes (64,6 %), dont 28/56 billets reconnus correctement et 25/26 photos sans billet rejetées correctement. Parmi les billets, 24 ont été rejetés et 4 confondus avec une autre valeur.
- Test : 22/42 prédictions correctes (52,4 %), dont 12/29 billets reconnus correctement et 10/13 photos sans billet rejetées correctement. Parmi les billets, 15 ont été rejetés et 2 confondus avec une autre valeur ; 3/13 photos sans billet ont reçu à tort une valeur de billet.
- Le problème principal observé est donc le rejet à tort de billets (faux rejets), en plus de quelques fausses acceptations de photos sans billet. La segmentation de l’arrière-plan est proposée comme hypothèse d’expérience, mais n’a pas encore été testée.
- Correction de `commun/plots.py` : la matrice de confusion ajoutait une colonne prédite `autres` alors que le prédicteur ne renvoie que les valeurs ou « billet non reconnu ». La matrice correcte est 6 × 6 (5 valeurs et la classe négative/rejet). Les métriques ne sont pas affectées par ce défaut de figure ; les PNG déjà produits restent à régénérer.
- Omar doit relancer lui-même `python baseline/run.py` avant d’utiliser cette matrice dans le rapport. Le lancement créera un nouveau dossier horodaté et préservera les anciens résultats.

## Rapport Word de baseline — 7 décembre 2026

- La nouvelle exécution `baseline_orb_20261207_090603_766569` contient la matrice corrigée et les métriques du dataset avec images sans billet.
- Création de `Rapport_SENTRA_Baseline.docx` à partir de cette exécution. Le document présente le dataset, la méthode ORB, le seuil, les métriques, l’analyse des erreurs et les limites sans inventer de résultats d’amélioration.
- Des cadres indiquent les emplacements des figures et leurs chemins locaux pour insertion manuelle. Les champs établissement, noms des membres, enseignant et devise sont laissés à compléter.
- Le DOCX et ses principales parties XML ont été vérifiés ; la baseline n’a pas été relancée lors de la création du rapport.

## Rapport étoffé — 7 décembre 2026

- Le rapport Word a été développé à environ dix pages pour donner plus de contexte sans ajouter de résultats non mesurés.
- Ajouts : parcours détaillé des modules et fonctions, explication chiffrée du seuil, matrice de confusion test en effectifs, distinction entre faux rejet et fausse acceptation, protocole d’expériences, paramètres, glossaire et références ORB/RANSAC/OpenCV.
- Les cadres d’insertion des figures et leurs chemins locaux ont été conservés.
- Le DOCX a été vérifié comme archive XML valide. Aucun script du système de reconnaissance ni aucune nouvelle évaluation n’a été exécuté.
