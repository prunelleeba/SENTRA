"""Interface en console pour la reconnaissance SENTRA et le benchmark complet."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline import config as settings
from baseline.pipeline import analyze_image, build_reference_index
from baseline.run import make_config, run_experiment


PARAMETER_FLAGS = {
    "max_image_side": "max_image_side",
    "orb_nfeatures": "orb_nfeatures",
    "orb_scale_factor": "orb_scale_factor",
    "orb_nlevels": "orb_nlevels",
    "ratio_test": "ratio_test",
    "min_matches": "min_matches",
    "ransac_reprojection_threshold": "ransac_reprojection_threshold",
}


def _latest_benchmark_config() -> tuple[dict[str, Any], Path | None]:
    """Charge la configuration et le seuil du dernier benchmark complet, s'ils existent."""
    cfg = make_config()
    results_root = Path(cfg["results_root"])
    run_dirs = sorted(
        (path for path in results_root.glob(f"{settings.EXPERIMENT_NAME}_*") if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    configurable_names = set(PARAMETER_FLAGS.values()) | {
        "detector", "random_seed", "threshold_rule"
    }

    for run_dir in run_dirs:
        config_path = run_dir / "config.json"
        threshold_path = run_dir / "seuil.json"
        if not (run_dir / "metrics.json").is_file() or not threshold_path.is_file():
            continue
        try:
            with threshold_path.open(encoding="utf-8") as stream:
                calibration = json.load(stream)
            if config_path.is_file():
                with config_path.open(encoding="utf-8") as stream:
                    saved_config = json.load(stream)
                cfg.update({key: value for key, value in saved_config.items() if key in configurable_names})
            cfg["rejection_threshold"] = calibration.get("threshold")
            return cfg, run_dir
        except (OSError, json.JSONDecodeError, TypeError):
            continue
    return cfg, None


def _parameters_from_args(args: argparse.Namespace) -> dict[str, Any]:
    parameters = {}
    for argument, config_name in PARAMETER_FLAGS.items():
        value = getattr(args, argument, None)
        if value is not None:
            parameters[config_name] = value
    return parameters


def _validate_parameters(parameters: dict[str, Any], rejection_threshold: int | None = None) -> None:
    ranges = {
        "max_image_side": (400, 2000),
        "orb_nfeatures": (200, 5000),
        "orb_scale_factor": (1.05, 1.8),
        "orb_nlevels": (3, 16),
        "ratio_test": (0.5, 0.95),
        "min_matches": (4, 20),
        "ransac_reprojection_threshold": (1.0, 15.0),
    }
    for name, value in parameters.items():
        minimum, maximum = ranges[name]
        if not minimum <= value <= maximum:
            raise ValueError(f"{name} doit être compris entre {minimum} et {maximum}.")
    if rejection_threshold is not None and not 0 <= rejection_threshold <= 5000:
        raise ValueError("rejection_threshold doit être compris entre 0 et 5000.")


def _format_value(value: str | None) -> str:
    labels = {
        "500": "500 FCFA",
        "1000": "1 000 FCFA",
        "2000": "2 000 FCFA",
        "5000": "5 000 FCFA",
        "10000": "10 000 FCFA",
        "billet non reconnu": "Billet non reconnu",
    }
    return labels.get(value, value or "aucun")


def _print_prediction(image_path: Path, result: dict[str, Any], cfg: dict[str, Any],
                      benchmark_dir: Path | None, output_dir: Path | None) -> None:
    print("\n=== SENTRA · Reconnaissance d'une photo ===")
    print(f"Photo                  : {image_path}")
    if benchmark_dir:
        print(f"Configuration de base  : dernier benchmark ({benchmark_dir.name})")
    else:
        print("Configuration de base  : baseline/config.py")
    print(f"Taille originale       : {result['original_size']['width']} × {result['original_size']['height']} px")
    print(f"Taille préparée        : {result['processed_size']['width']} × {result['processed_size']['height']} px")
    print(f"Points clés ORB        : {result['keypoint_count']}")
    print(f"Descripteurs           : {result['descriptor_count']} × {result['descriptor_width_bytes']} octets")
    print(f"Appariements Lowe      : {result['good_match_count']}")
    print(f"Meilleure référence    : {result['best_reference'] or 'aucune'}")
    print(f"Inliers RANSAC         : {result['inlier_count']}")
    print(f"Autres appariements    : {result['outlier_count']}")
    print("Scores par dénomination:")
    for denomination, score in sorted(result["scores_by_value"].items(), key=lambda item: int(item[0])):
        print(f"  {_format_value(denomination):16} {score:>5} inliers")
    print(f"Valeur candidate       : {_format_value(result['candidate_value'])}")
    threshold = result["threshold"]
    threshold_text = f"{threshold} inliers" if threshold is not None else "aucun seuil calibré"
    print(f"Seuil de rejet         : {threshold_text}")
    print(f"Décision finale        : {_format_value(result['value'])}")
    print(f"Temps                  : {result['time_ms']:.2f} ms")
    print("\nParamètres utilisés:")
    for name in PARAMETER_FLAGS.values():
        print(f"  {name:34} {cfg[name]}")

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        previews = result["preview_images"]
        preview_names = {
            "grayscale": "02_niveaux_de_gris.jpg",
            "keypoints": "03_points_orb.jpg",
            "matches": "04_appariements.jpg",
            "inliers": "05_inliers_ransac.jpg",
        }
        saved = []
        for key, filename in preview_names.items():
            path = output_dir / filename
            if not cv2.imwrite(str(path), previews[key]):
                raise OSError(f"Impossible d'enregistrer l'aperçu : {path}")
            saved.append(path)
        report = {key: value for key, value in result.items() if key != "preview_images"}
        report["photo"] = str(image_path)
        report["parameters"] = {name: cfg[name] for name in (*PARAMETER_FLAGS.values(), "rejection_threshold")}
        report_path = output_dir / "resultat.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        saved.append(report_path)
        print(f"\nRésultats détaillés enregistrés dans : {output_dir}")
        for path in saved:
            print(f"  - {path.name}")


def recognize_image(image_path: Path, overrides: dict[str, Any] | None = None,
                    threshold_override: int | None = None,
                    output_dir: Path | None = None) -> dict[str, Any]:
    """Prépare les références et affiche toutes les étapes calculées pour une photo."""
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Photo introuvable : {image_path}")

    cfg, benchmark_dir = _latest_benchmark_config()
    if overrides:
        _validate_parameters(overrides, threshold_override)
        cfg.update(overrides)
    elif threshold_override is not None:
        _validate_parameters({}, threshold_override)
    if threshold_override is not None:
        cfg["rejection_threshold"] = threshold_override

    print("Indexation des références pour cette configuration...")
    reference_index = build_reference_index(cfg)
    reference_count = sum(len(group) for group in reference_index.values())
    print(f"Index prêt : {reference_count} image(s) de référence.")
    result = analyze_image(image_path, cfg, reference_index)
    _print_prediction(image_path, result, cfg, benchmark_dir, output_dir)
    return result


def _print_benchmark_summary(result: dict[str, Any]) -> None:
    print("\n=== SENTRA · Résultats validation/test ===")
    threshold = result["calibration"].get("threshold")
    print(f"Seuil calibré sur validation : {threshold if threshold is not None else 'non disponible'} inliers")
    for split in ("validation", "test"):
        metrics = result["metrics"][split]
        print(f"\n{split.capitalize()} — {metrics['count']} photos")
        print(f"  Exactitude globale       : {metrics['global_accuracy']:.1%}")
        print(f"  Exactitude sur billets   : {metrics['bill_accuracy']:.1%}")
        reject_rate = metrics["correct_rejection_rate"]
        false_reject = metrics["false_rejection_rate"]
        print(f"  Rejet correct sans billet: {reject_rate:.1%}" if reject_rate is not None else "  Rejet correct sans billet: non calculé")
        print(f"  Faux rejet de billets    : {false_reject:.1%}" if false_reject is not None else "  Faux rejet de billets    : non calculé")
        print(f"  Temps moyen              : {metrics['mean_time_ms']:.2f} ms/photo")
    print(f"\nTous les fichiers de cette exécution : {result['result_dir']}")
    print("Paramètres utilisés :")
    for name in PARAMETER_FLAGS.values():
        print(f"  {name:34} {result['config'][name]}")


def run_evaluation(overrides: dict[str, Any] | None = None,
                   use_baseline_config: bool = False) -> dict[str, Any]:
    """Lance le benchmark avec la dernière configuration ou les valeurs baseline."""
    parameters = {}
    if not use_baseline_config:
        latest_cfg, latest_dir = _latest_benchmark_config()
        if latest_dir:
            parameters.update({name: latest_cfg[name] for name in PARAMETER_FLAGS.values()})
    parameters.update(overrides or {})
    result = run_experiment(parameters or None)
    _print_benchmark_summary(result)
    return result


def _add_parameter_arguments(parser: argparse.ArgumentParser, include_threshold: bool) -> None:
    parser.add_argument("--max-image-side", dest="max_image_side", type=int, help="Côté maximal après redimensionnement")
    parser.add_argument("--orb-nfeatures", dest="orb_nfeatures", type=int, help="Nombre maximal de points ORB")
    parser.add_argument("--orb-scale-factor", dest="orb_scale_factor", type=float, help="Facteur d'échelle de la pyramide ORB")
    parser.add_argument("--orb-nlevels", dest="orb_nlevels", type=int, help="Nombre de niveaux ORB")
    parser.add_argument("--ratio-test", dest="ratio_test", type=float, help="Ratio de Lowe")
    parser.add_argument("--min-matches", dest="min_matches", type=int, help="Correspondances minimales avant RANSAC")
    parser.add_argument("--ransac-threshold", dest="ransac_reprojection_threshold", type=float,
                        help="Tolérance de reprojection RANSAC en pixels")
    if include_threshold:
        parser.add_argument("--rejection-threshold", type=int,
                            help="Seuil manuel en inliers (par défaut : dernier seuil calibré)")


def _interactive_menu() -> int:
    print("\nSENTRA — Reconnaissance de billets par ORB")
    print("1. Reconnaître une photo")
    print("2. Recalculer le benchmark validation/test")
    print("0. Quitter")
    try:
        choice = input("\nChoix : ").strip()
        if choice == "0":
            print("Fin.")
            return 0
        if choice == "1":
            raw_path = input("Chemin de la photo : ").strip().strip("\"").strip("'")
            if not raw_path:
                print("Aucun chemin fourni.", file=sys.stderr)
                return 2
            save = input("Enregistrer aussi les images des étapes ? [o/N] : ").strip().lower() in {"o", "oui", "y", "yes"}
            output_dir = None
            if save:
                stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
                output_dir = Path(settings.RESULTS_ROOT) / f"console_recognition_{stamp}"
            recognize_image(Path(raw_path), output_dir=output_dir)
            return 0
        if choice == "2":
            run_evaluation()
            return 0
        print("Choix inconnu. Relance le programme et choisis 1, 2 ou 0.", file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):
        print("\nInterruption.")
        return 130
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interface console SENTRA : reconnaissance ORB d'une photo ou benchmark complet."
    )
    commands = parser.add_subparsers(dest="command")

    predict_parser = commands.add_parser("predict", help="Reconnaître une photo")
    predict_parser.add_argument("photo", type=Path, help="Chemin de la photo à analyser")
    predict_parser.add_argument("--output-dir", type=Path,
                                help="Enregistrer les images intermédiaires et le rapport JSON dans ce dossier")
    _add_parameter_arguments(predict_parser, include_threshold=True)

    evaluate_parser = commands.add_parser("evaluate", help="Calibrer sur validation puis évaluer le test")
    _add_parameter_arguments(evaluate_parser, include_threshold=False)
    evaluate_parser.add_argument("--baseline-config", action="store_true",
                                 help="Utiliser les valeurs de baseline/config.py au lieu de celles du dernier benchmark")

    args = parser.parse_args()
    if args.command is None:
        return _interactive_menu()

    try:
        overrides = _parameters_from_args(args)
        _validate_parameters(overrides, getattr(args, "rejection_threshold", None))
        if args.command == "predict":
            recognize_image(
                args.photo,
                overrides=overrides,
                threshold_override=args.rejection_threshold,
                output_dir=args.output_dir,
            )
        else:
            run_evaluation(overrides, use_baseline_config=args.baseline_config)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
