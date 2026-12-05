"""Commande de prédiction pour une photo unique ; réutilise l'index des références."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline.config import EXPERIMENT_NAME, RESULTS_ROOT
from baseline.pipeline import build_reference_index, predict
from baseline.run import make_config


def main() -> None:
    """Lit le chemin d'une image, charge les références et affiche la prédiction en français."""
    parser = argparse.ArgumentParser(description="Reconnaît la valeur d'un billet sur une photo.")
    parser.add_argument("photo", type=Path, help="Chemin de la photo à analyser")
    args = parser.parse_args()
    if not args.photo.is_file():
        parser.error(f"Photo introuvable : {args.photo}")
    cfg = make_config()
    result_dirs = sorted(
        (path for path in Path(RESULTS_ROOT).glob(f"{EXPERIMENT_NAME}_*") if path.is_dir()),
        reverse=True,
    )
    for result_dir in result_dirs:
        threshold_path = result_dir / "seuil.json"
        if threshold_path.is_file():
            with threshold_path.open("r", encoding="utf-8") as stream:
                cfg["rejection_threshold"] = json.load(stream).get("threshold")
            break
    reference_index = build_reference_index(cfg)
    result = predict(args.photo, cfg, reference_index)
    print(f"Valeur : {result['value']}")
    print(f"Score : {result['score']} inliers")
    print(f"Meilleure référence : {result['best_reference'] or 'aucune'}")
    print(f"Temps : {result['time_ms']:.2f} ms")


if __name__ == "__main__":
    main()
