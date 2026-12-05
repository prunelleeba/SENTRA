# Consignes pour le groupe SENTRA

Lisez ce document avant de commencer votre travail sur le projet. Le groupe compte cinq membres.

## 1. Créez votre journal personnel

Chaque membre crée à la racine du dépôt un fichier Markdown portant son prénom, par exemple `PRENOM.md`, sur le modèle de `OMAR.md`. Nommez ce fichier à votre prénom : **ne renommez pas `note.md`**, qui reste le guide commun.

Dans votre journal, consignez avec des dates les changements faits, les fichiers ajoutés, vos paramètres, vos résultats, vos interprétations et les problèmes rencontrés. Ces notes serviront à préparer le rapport final.

## 2. Organisation du code partagé et individuel

- `commun/` est partagé par toute l’équipe. Chaque membre l’importe et l’utilise tel quel : ne le renommez pas, ne le copiez pas dans votre dossier personnel et n’y faites pas de modifications propres à votre expérience.
- `baseline/` est la version de référence commune. Elle contient le pipeline et le notebook modèle.
- Après présentation et examen des résultats à jour de la baseline par Omar, l’équipe recevra le feu vert pour la phase des expériences individuelles. N’effectuez pas de copie individuelle et ne changez pas les paramètres avant ce feu vert. Omar précisera alors comment les dossiers `membre_1/` à `membre_5/` seront préparés.
- Pour comparer les systèmes, ne changez qu’un paramètre ou une étape à la fois et notez l’hypothèse dans votre journal.

## 3. Branche Git individuelle

Avant de modifier le code, chaque membre crée et utilise sa propre branche à partir de la branche principale à jour. Exemple :

```bash
git switch -c travail/prenom
```

Remplacez `prenom` par votre prénom. Faites vos commits et poussez vos changements sur cette branche ; ne travaillez pas directement sur la branche principale.

## 4. À quoi sert le notebook ?

`baseline/notebooks/00_modele_experience.ipynb` est un carnet pour décrire une hypothèse, préparer une configuration d’expérience, changer un seul paramètre, appeler les fonctions communes d’évaluation et noter une décision. Il ne remplace pas le pipeline et ne doit pas contenir une deuxième implémentation du prétraitement ou des métriques.

Le prétraitement réellement exécuté par le système (niveaux de gris et redimensionnement) se trouve dans `baseline/pipeline.py`. Le notebook appelle ce pipeline.

## 5. Dataset local

- `/dataset/` est ignoré par Git : les images et les manifestes restent sur les ordinateurs du groupe et ne doivent pas être poussés.
- Omar transmettra les données au groupe dans une archive ZIP via WhatsApp. Téléchargez puis décompressez l’archive sur votre ordinateur ; copiez les images extraites dans les dossiers `dataset/` correspondants. Ne poussez ni l’archive ZIP ni le dossier de données.
- Après avoir récupéré les données par le moyen convenu, conservez les dossiers `references`, `validation` et `test`, avec les sous-dossiers `500`, `1000`, `2000`, `5000`, `10000` et `aucun` pour les photos sans billet.
- Les images recto et verso sont des fichiers distincts, étiquetés par la valeur du billet. L’étiquette est déduite du dossier qui contient la photo.
- Ne renommez, ne recomprimez, ne modifiez et ne redistribuez pas les images entre les dossiers. Gardez le split transmis par Omar.
- `dataset/labels.csv` est un manifeste local facultatif ; le système n’en dépend pas. Les résultats de chaque expérience, eux, sont conservés dans son dossier `results/`.
- Ne modifiez pas le partage des images sans décision de groupe et sans noter les changements dans votre journal.

## 6. Baseline : ordre de travail

Omar exécutera la baseline sur le dataset mis à jour et partagera les résultats pour que le groupe les examine avant les modifications individuelles. Les résultats actuellement présents dans le dépôt datent du premier passage, avant l’ajout des photos sans billet ; ils ne mesurent donc pas encore le rejet sur le jeu mis à jour.

Après le feu vert, Omar communiquera les instructions d’installation et d’exécution correspondant aux dossiers individuels préparés. Chaque lancement crée un dossier de résultats horodaté distinct et ajoute ses métriques au journal `experiments_log.csv` : gardez ces dossiers pour pouvoir comparer les essais. Chaque membre conservera ses sorties dans son propre dossier `results/` et décrira ses conclusions dans son journal. Les métriques et figures doivent venir des modules de `commun/` afin que les comparaisons utilisent les mêmes règles.

## 7. README et rapport

Mettez à jour votre journal pour chaque expérience. Signalez à Omar les décisions qui concernent tout le groupe ; elles seront ajoutées à `OMAR.md`. Le `README.md` décrit l’installation et l’utilisation du dépôt : actualisez-le si les commandes ou dépendances communes changent.
