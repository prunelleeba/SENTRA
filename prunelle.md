# Journal Prunelle — 6 décembre 2026

## Dataset, baseline et interface web

- Vérification des ensembles : 194 références, 82 images de validation, 42 images de test. Le manifeste local contient 318 chemins présents et étiquettes cohérentes. Les dossiers de billets de présentation sous `sentra_frontend/billets/` ne servent pas à la reconnaissance.
- Comparaison des ratios de Lowe `0.70` et `0.80` sur validation seulement. Le ratio `0.70`, calibré au seuil de 39 inliers, obtient le meilleur objectif observé (0.7946 contre 0.6518) et est retenu dans la configuration partagée.
- Exécution finale enregistrée dans `baseline/results/baseline_orb_20261206_051913_033819/` : exactitude globale 71.95 % en validation et 66.67 % en test ; exactitude sur billets 58.93 % et 58.62 % ; rejet correct sans billet 100 % et 84.62 %. Temps moyens : environ 1 056 ms et 1 213 ms par photo.
- Ajout du backend Flask `sentra_frontend/app.py` et de l’API `/api/predict` / `/api/health`. Le frontend envoie maintenant la photo sélectionnée au pipeline ORB, affiche sa décision, son score, le candidat et le temps, et ajoute le résultat à l’historique de session.
- Mise à jour du HTML, des instructions de lancement, des visuels documentés et du rapport de performances. Vérifications du parcours Flask, des erreurs d’upload, des ressources statiques, de la syntaxe JavaScript et de la compilation Python réussies.

## Limite observée

Le découpage se fait par photo : recto et verso du même numéro peuvent traverser les ensembles. L’évaluation doit donc rester prudente jusqu’à un futur partage par billet physique.
