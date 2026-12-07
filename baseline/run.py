"""Point d'entrée de bout en bout : indexe les références, calibre sur validation, évalue test et trace."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline import config as settings
from baseline.pipeline import build_reference_index, draw_inlier_example, predict
from commun.calibrate_threshold import choose_threshold
from commun.data_utils import list_images
from commun.evaluate import collect_predictions, evaluate


def make_config() -> dict:
    """Assemble les paramètres actifs à partir de baseline/config.py."""
    return {
        "project_root": str(PROJECT_ROOT),
        "dataset_root": str(settings.DATASET_ROOT),
        "experiment_name": settings.EXPERIMENT_NAME,
        "results_root": str(settings.RESULTS_ROOT),
        "detector": settings.DETECTOR,
        "orb_nfeatures": settings.ORB_NFEATURES,
        "orb_scale_factor": settings.ORB_SCALE_FACTOR,
        "orb_nlevels": settings.ORB_NLEVELS,
        "max_image_side": settings.MAX_IMAGE_SIDE,
        "ratio_test": settings.RATIO_TEST,
        "min_matches": settings.MIN_MATCHES,
        "ransac_reprojection_threshold": settings.RANSAC_REPROJECTION_THRESHOLD,
        "rejection_threshold": settings.REJECTION_THRESHOLD,
        "random_seed": settings.RANDOM_SEED,
        "threshold_rule": settings.THRESHOLD_RULE,
        "class_labels": ["500", "1000", "2000", "5000", "10000"],
    }

# orchestre l’évaluation complète :
#1. prépare l’index des références ;
#2. fait un passage d’échauffement qui n’est pas compté dans les temps ;
#3. calcule les scores bruts sur validation ;
#4. choisit le seuil ;
#5. calcule les résultats sur validation et test avec ce seuil.
def run_experiment(overrides: dict | None = None) -> dict:
    """Run a full validation/test benchmark, optionally using one session's parameters."""
    cfg = make_config()
    if overrides:
        cfg.update(overrides)
    cv2.setRNGSeed(int(cfg["random_seed"]))
    run_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    cfg["run_id"] = run_id
    result_dir = Path(cfg["results_root"]) / f"{cfg['experiment_name']}_{run_id}"
    result_dir.mkdir(parents=True, exist_ok=True)
    print("Pré-calcul des points et descripteurs des références...")
    reference_index = build_reference_index(cfg)
    reference_count = sum(len(group) for group in reference_index.values())
    print(f"Index prêt : {reference_count} image(s) de référence.")

    reference_samples = list_images(Path(cfg["dataset_root"]), "references")
    if reference_samples:
        print("Passage d'échauffement (temps non inclus dans les mesures)...")
        predict(reference_samples[0].path, cfg, reference_index)

    print("Calcul des scores bruts sur validation pour calibrer le seuil...")
    raw_validation = collect_predictions(predict, cfg, "validation", reference_index)
    calibration = choose_threshold(raw_validation)
    threshold = calibration["threshold"]
    cfg["rejection_threshold"] = threshold
    with (result_dir / "seuil.json").open("w", encoding="utf-8") as stream:
        json.dump(calibration, stream, ensure_ascii=False, indent=2)
    if threshold is None:
        print(calibration["reason"])
        print("Aucun seuil n'est inventé ; la décision conserve la meilleure classe candidate.")
    else:
        print(f"Seuil retenu : {threshold} inliers.")

    with (result_dir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump({key: value for key, value in cfg.items() if key not in {"project_root", "dataset_root", "results_root"}},
                  stream, ensure_ascii=False, indent=2)

    validation_result = evaluate(
        predict, cfg, "validation", result_dir, reference_index, threshold,
        raw_predictions=raw_validation, raw_validation=raw_validation, calibration=calibration,
        draw_example=draw_inlier_example,
    )
    test_result = evaluate(
        predict, cfg, "test", result_dir, reference_index, threshold,
        raw_validation=raw_validation, calibration=calibration, draw_example=draw_inlier_example,
    )
    all_metrics = {"validation": validation_result["metrics"], "test": test_result["metrics"]}
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(all_metrics, stream, ensure_ascii=False, indent=2)

    result_lines = [
        f"# Résumé — {cfg['experiment_name']}",
        "",
        f"- Identifiant de cette exécution : `{run_id}`",
        f"- Dossier des résultats : `{result_dir}`",
        "",
        "Baseline ORB avec test du ratio et homographie RANSAC.",
        "",
        f"- Références indexées : {reference_count}",
        f"- Seuil : {threshold if threshold is not None else 'non calibré'}",
        f"- Calibration : {calibration['status']}",
        f"- Images sans billet en validation : {calibration.get('negative_count', 0)}",
        "",
        "## Résultats", "",
    ]
    for split, metrics in all_metrics.items():
        result_lines.extend([
            f"### {split}", "",
            f"- Images évaluées : {metrics['count']} (billets : {metrics['bill_count']}, sans billet : {metrics['negative_count']})",
            f"- Exactitude globale : {metrics['global_accuracy']}",
            f"- Exactitude sur billets : {metrics['bill_accuracy']}",
            f"- Rejet correct : {metrics['correct_rejection_rate']}",
            f"- Faux rejet : {metrics['false_rejection_rate']}",
            f"- Temps moyen : {metrics['mean_time_ms']} ms ; médian : {metrics['median_time_ms']} ms", "",
        ])
    if threshold is None:
        result_lines.extend(["## Limite actuelle", "",
                             calibration["reason"],
                             "Les résultats ne mesurent donc pas le comportement de rejet jusqu'à l'ajout d'images négatives.", ""])
    (result_dir / "RESUME.md").write_text("\n".join(result_lines), encoding="utf-8")
    index_lines = [
        f"# Index des résultats — {cfg['experiment_name']}", "",
        f"- Identifiant de cette exécution : `{run_id}`.",
        "- `config.json` : paramètres utilisés.",
        "- `seuil.json` : résultat de la calibration sur validation.",
        "- `metrics.json` : mesures regroupées de validation et test.",
        "- `metrics_validation.json`, `metrics_test.json` : mesures détaillées par ensemble.",
        "- `predictions_validation.csv`, `predictions_test.csv` : prédictions par photo.",
        "- `RESUME.md` : résumé lisible des résultats et limites.",
        "- `figures/INDEX.md` : index des graphiques du rapport.",
    ]
    (result_dir / "INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"Résultats enregistrés dans : {result_dir}")
    return {"metrics": all_metrics, "calibration": calibration, "result_dir": str(result_dir), "config": cfg}


def main() -> None:
    """Command-line entry point for the shared baseline configuration."""
    run_experiment()


if __name__ == "__main__":
    main()
