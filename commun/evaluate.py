"""Évaluation commune : prédictions, métriques, journaux et appels aux graphiques."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable
import csv
import json
import statistics

from commun.data_utils import ImageSample, list_images
from commun.plots import generate_all_plots


REJECT_LABEL = "billet non reconnu"


def collect_predictions(predict: Callable, cfg: dict[str, Any], ensemble: str,
                        reference_index: dict[str, Any]) -> list[dict[str, Any]]:
    """Exécute une fois le pipeline sans appliquer de seuil, afin de conserver les scores bruts."""
    samples = list_images(Path(cfg["dataset_root"]), ensemble)
    raw_cfg = dict(cfg)
    raw_cfg["rejection_threshold"] = None
    rows = []
    for number, sample in enumerate(samples, start=1):
        result = predict(sample.path, raw_cfg, reference_index)
        rows.append({
            "path": str(sample.path),
            "true_label": sample.label,
            "candidate_value": result["value"],
            "score": int(result["score"]),
            "best_reference": result["best_reference"],
            "best_reference_path": str(result["best_reference_path"]) if result["best_reference_path"] else "",
            "time_ms": float(result["time_ms"]),
            "condition": sample.condition,
        })
        if number == 1 or number == len(samples) or number % 10 == 0:
            print(f"Évaluation {ensemble} : {number}/{len(samples)} photo(s)")
    return rows


def _make_final_rows(raw_rows: list[dict[str, Any]], threshold: int | None) -> list[dict[str, Any]]:
    """Applique le seuil calibré aux scores bruts sans relancer les prédictions."""
    rows = []
    for source in raw_rows:
        row = dict(source)
        rejected = threshold is not None and int(row["score"]) < int(threshold)
        row["predicted_value"] = REJECT_LABEL if rejected else row["candidate_value"]
        row["correct"] = (
            row["predicted_value"] == REJECT_LABEL if row["true_label"] == "autres"
            else row["predicted_value"] == row["true_label"]
        )
        rows.append(row)
    return rows


def calculate_metrics(rows: list[dict[str, Any]], threshold: int | None) -> dict[str, Any]:
    """Calcule les mesures globales, sur billets, sur images négatives et les temps."""
    total = len(rows)
    bill_rows = [row for row in rows if row["true_label"] != "autres"]
    negative_rows = [row for row in rows if row["true_label"] == "autres"]
    times = [float(row["time_ms"]) for row in rows]
    correct = sum(bool(row["correct"]) for row in rows)
    bill_accuracy = sum(bool(row["correct"]) for row in bill_rows) / len(bill_rows) if bill_rows else None
    correct_rejection = (
        sum(row["predicted_value"] == REJECT_LABEL for row in negative_rows) / len(negative_rows)
        if negative_rows else None
    )
    false_rejection = (
        sum(row["predicted_value"] == REJECT_LABEL for row in bill_rows) / len(bill_rows)
        if bill_rows else None
    )
    return {
        "count": total,
        "bill_count": len(bill_rows),
        "negative_count": len(negative_rows),
        "global_accuracy": correct / total if total else None,
        "bill_accuracy": bill_accuracy,
        "correct_rejection_rate": correct_rejection,
        "false_rejection_rate": false_rejection,
        "mean_time_ms": statistics.fmean(times) if times else None,
        "median_time_ms": statistics.median(times) if times else None,
        "rejection_threshold_inliers": threshold,
    }


def _write_predictions(rows: list[dict[str, Any]], path: Path, project_root: Path) -> None:
    """Écrit le tableau des prédictions demandé pour l'analyse et la reproductibilité."""
    columns = ["fichier", "valeur_vraie", "valeur_predite", "score", "meilleure_reference", "temps_ms", "correct"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            try:
                image_name = Path(row["path"]).resolve().relative_to(project_root.resolve()).as_posix()
            except ValueError:
                image_name = Path(row["path"]).name
            writer.writerow({
                "fichier": image_name,
                "valeur_vraie": row["true_label"],
                "valeur_predite": row["predicted_value"],
                "score": row["score"],
                "meilleure_reference": row["best_reference"],
                "temps_ms": f"{row['time_ms']:.6f}",
                "correct": row["correct"],
            })


def _append_experiment_log(rows: list[dict[str, Any]], metrics: dict[str, Any], cfg: dict[str, Any],
                           ensemble: str, result_dir: Path) -> None:
    """Ajoute les métriques de cet ensemble au journal CSV commun des expériences."""
    log_path = Path(cfg["results_root"]) / "experiments_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["date", "nom", "description", "ensemble", "exactitude_globale", "exactitude_billets",
               "rejet_correct", "faux_rejet", "temps_moyen_ms", "seuil", "decision"]
    exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "nom": f"{cfg['experiment_name']}_{cfg.get('run_id', 'sans_id')}",
            "description": "Baseline ORB, ratio de Lowe et homographie RANSAC",
            "ensemble": ensemble,
            "exactitude_globale": metrics["global_accuracy"],
            "exactitude_billets": metrics["bill_accuracy"],
            "rejet_correct": metrics["correct_rejection_rate"],
            "faux_rejet": metrics["false_rejection_rate"],
            "temps_moyen_ms": metrics["mean_time_ms"],
            "seuil": metrics["rejection_threshold_inliers"],
            "decision": "",
        })


def evaluate(predict: Callable, cfg: dict[str, Any], ensemble: str, output_dir: Path,
             reference_index: dict[str, Any], threshold: int | None,
             raw_predictions: list[dict[str, Any]] | None = None,
             raw_validation: list[dict[str, Any]] | None = None,
             calibration: dict[str, Any] | None = None, draw_example=None) -> dict[str, Any]:
    """Évalue validation ou test, réutilise les scores fournis si disponibles et sauvegarde les résultats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if raw_predictions is None:
        raw_predictions = collect_predictions(predict, cfg, ensemble, reference_index)
    rows = _make_final_rows(raw_predictions, threshold)
    metrics = calculate_metrics(rows, threshold)
    project_root = Path(cfg["project_root"])
    _write_predictions(rows, output_dir / f"predictions_{ensemble}.csv", project_root)
    with (output_dir / f"metrics_{ensemble}.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2)
    labels = list(cfg["class_labels"]) + ["autres"]
    date_text = datetime.now().astimezone().strftime("%Y-%m-%d")
    generate_all_plots(
        rows, labels, output_dir, cfg["experiment_name"], int(cfg["random_seed"]), date_text,
        ensemble, threshold, reference_index, cfg, raw_validation, calibration,
        draw_example,
    )
    _append_experiment_log(rows, metrics, cfg, ensemble, output_dir)
    return {"metrics": metrics, "rows": rows, "raw_predictions": raw_predictions}
