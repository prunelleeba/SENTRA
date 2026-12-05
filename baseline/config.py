"""Paramètres de la baseline ; ce fichier est copié comme configuration d'expérience."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "dataset"
EXPERIMENT_NAME = "baseline_orb"  # Nom du dossier d'expérience et préfixe des figures.
RESULTS_ROOT = PROJECT_ROOT / "baseline" / "results"  # Dossier de sortie ; les résultats sont conservés par Git.

# Détecteur de points : ORB est la seule méthode implémentée dans cette baseline.
# Augmenter nfeatures extrait plus de points et augmente le coût de calcul.
DETECTOR = "orb"
ORB_NFEATURES = 1500  # Plus haut : davantage de points possibles, traitement plus long.
ORB_SCALE_FACTOR = 1.2  # Plus haut : pyramide plus espacée, moins de niveaux intermédiaires.
ORB_NLEVELS = 8  # Plus haut : meilleure couverture d'échelles, calcul plus long.

# Prétraitement : image grise et redimensionnement pour borner le coût mémoire/calcul.
# Augmenter MAX_IMAGE_SIDE conserve plus de détails mais ralentit le traitement.
MAX_IMAGE_SIDE = 1000

# Appariement et géométrie.
# Un ratio plus strict garde moins de correspondances, souvent plus fiables.
RATIO_TEST = 0.75
# En dessous de ce nombre de correspondances, l'homographie n'est pas estimée.
MIN_MATCHES = 4
# Augmenter ce seuil RANSAC tolère plus d'erreur géométrique au prix de faux inliers.
RANSAC_REPROJECTION_THRESHOLD = 5.0

# Rejet calibré uniquement sur validation ; None signifie qu'aucun seuil n'est calibré.
REJECTION_THRESHOLD = None
# Graine fixée pour les choix aléatoires OpenCV, notamment RANSAC.
RANDOM_SEED = 20261204
# Règle de seuil : moyenne exactitude billets et rejet correct ; égalité départagée par le seuil supérieur.
THRESHOLD_RULE = "maximiser la moyenne de l'exactitude billets et du rejet correct ; égalité : seuil supérieur"

