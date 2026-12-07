"""Graphiques annotés pour le rapport ; ils sont appelés par `commun.evaluate`."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"bleu": "#0072B2", "orange": "#D55E00", "vert": "#009E73", "violet": "#CC79A7"}


def _footer(fig, experiment: str, seed: int, date_text: str) -> None:
    """Ajoute les informations de reproductibilité en pied de figure."""
    fig.text(0.01, 0.01, f"Expérience : {experiment} | Graine : {seed} | Date : {date_text}", fontsize=7)


def _finish(fig, path: Path, experiment: str, seed: int, date_text: str) -> None:
    """Finalise et sauvegarde une figure PNG à 200 dpi."""
    _footer(fig, experiment, seed, date_text)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(rows: list[dict[str, Any]], labels: list[str], path: Path,
                   experiment: str, seed: int, date_text: str, ensemble: str) -> None:
    """Trace les effectifs et les pourcentages normalisés par ligne."""
    # Les vraies classes incluent `autres`, mais le système prédit seulement
    # une valeur de billet ou le rejet : cette matrice doit donc avoir 6 x 6 cases.
    axes_labels = [label for label in labels if label != "autres"] + ["billet non reconnu"]
    matrix = np.zeros((len(labels), len(axes_labels)), dtype=int)
    for row in rows:
        true_label = "autres" if row["true_label"] == "autres" else row["true_label"]
        pred_label = row["predicted_value"]
        if true_label in labels and pred_label in axes_labels:
            matrix[labels.index(true_label), axes_labels.index(pred_label)] += 1
    row_totals = matrix.sum(axis=1)
    fig, ax = plt.subplots(figsize=(max(8, len(axes_labels) * 1.1), max(5, len(labels) * 0.85)))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Effectif")
    ax.set_xticks(range(len(axes_labels)), axes_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Valeur prédite")
    ax.set_ylabel("Valeur vraie")
    ax.set_title(f"Matrice de confusion — {ensemble} (N = {len(rows)})")
    for row_index in range(len(labels)):
        for column_index in range(len(axes_labels)):
            denominator = row_totals[row_index]
            percent = 100.0 * matrix[row_index, column_index] / denominator if denominator else 0.0
            color = "white" if matrix[row_index, column_index] > matrix.max() / 2 else "black"
            ax.text(column_index, row_index, f"{matrix[row_index, column_index]}\n{percent:.1f}%",
                    ha="center", va="center", color=color, fontsize=8)
    _finish(fig, path, experiment, seed, date_text)


def plot_score_distribution(rows: list[dict[str, Any]], threshold: int | None, path: Path,
                            experiment: str, seed: int, date_text: str, ensemble: str) -> None:
    """Compare les scores d'inliers des billets et des photos sans billet."""
    bill_scores = [row["score"] for row in rows if row["true_label"] != "autres"]
    negative_scores = [row["score"] for row in rows if row["true_label"] == "autres"]
    values = bill_scores + negative_scores
    bins = max(5, min(20, len(set(values)))) if values else 5
    fig, ax = plt.subplots(figsize=(8, 5))
    if bill_scores:
        ax.hist(bill_scores, bins=bins, alpha=0.7, color=COLORS["bleu"], label=f"Billets (n={len(bill_scores)})")
    if negative_scores:
        ax.hist(negative_scores, bins=bins, alpha=0.7, color=COLORS["orange"], label=f"Sans billet (n={len(negative_scores)})")
    if threshold is not None:
        ax.axvline(threshold, color=COLORS["vert"], linestyle="--", label=f"Seuil = {threshold} inliers")
        ax.annotate(f"seuil = {threshold} inliers", xy=(threshold, 0.95), xycoords=("data", "axes fraction"),
                    xytext=(6, -5), textcoords="offset points", color=COLORS["vert"])
    if not bill_scores and not negative_scores:
        ax.text(0.5, 0.5, "Aucune photo évaluée", transform=ax.transAxes, ha="center")
    ax.set_title(f"Distribution des scores d'inliers — {ensemble} (N = {len(rows)})")
    ax.set_xlabel("Nombre d'inliers ORB")
    ax.set_ylabel("Nombre de photos")
    if bill_scores or negative_scores or threshold is not None:
        ax.legend(loc="best")
    _finish(fig, path, experiment, seed, date_text)


def plot_threshold_curve(rows: list[dict[str, Any]], calibration: dict[str, Any], path: Path,
                         experiment: str, seed: int, date_text: str) -> None:
    """Trace exactitude sur billets et taux de rejet correct en fonction du seuil validation."""
    bill_rows = [row for row in rows if row["true_label"] != "autres"]
    negative_rows = [row for row in rows if row["true_label"] == "autres"]
    fig, ax = plt.subplots(figsize=(8, 5))
    if bill_rows and negative_rows:
        scores = sorted({int(row["score"]) for row in rows})
        thresholds = sorted(set(scores + [max(scores) + 1]))
        bill_accuracy, rejection = [], []
        for threshold in thresholds:
            bill_accuracy.append(sum(row["candidate_value"] == row["true_label"] and row["score"] >= threshold
                                     for row in bill_rows) / len(bill_rows))
            rejection.append(sum(row["score"] < threshold for row in negative_rows) / len(negative_rows))
        ax.plot(thresholds, bill_accuracy, marker="o", color=COLORS["bleu"], label="Exactitude sur billets")
        ax.plot(thresholds, rejection, marker="s", color=COLORS["orange"], label="Rejet correct")
        threshold = calibration.get("threshold")
        if threshold is not None:
            ax.axvline(threshold, color=COLORS["vert"], linestyle="--")
            ax.annotate(f"seuil retenu = {threshold}", (threshold, 0.5), xytext=(5, 8),
                        textcoords="offset points", color=COLORS["vert"])
    else:
        ax.text(0.5, 0.5, calibration.get("reason", "Données validation insuffisantes"),
                transform=ax.transAxes, ha="center", va="center", wrap=True)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Calibration du seuil sur validation (N = {len(rows)})")
    ax.set_xlabel("Seuil de rejet (inliers)")
    ax.set_ylabel("Taux")
    if bill_rows and negative_rows:
        ax.legend(loc="best")
    _finish(fig, path, experiment, seed, date_text)


def plot_conditions(rows: list[dict[str, Any]], path: Path, experiment: str,
                    seed: int, date_text: str, ensemble: str) -> bool:
    """Trace l'exactitude par condition si des étiquettes de condition existent."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("condition"):
            grouped.setdefault(row["condition"], []).append(row)
    if not grouped:
        return False
    names = sorted(grouped)
    counts = [len(grouped[name]) for name in names]
    accuracies = [sum(row["correct"] for row in grouped[name]) / len(grouped[name]) for name in names]
    fig, ax = plt.subplots(figsize=(max(7, len(names)), 5))
    bars = ax.bar(names, accuracies, color=COLORS["bleu"])
    for bar, accuracy, count in zip(bars, accuracies, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{accuracy:.1%}\nn={count}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Exactitude par condition — {ensemble} (N = {sum(counts)})")
    ax.set_xlabel("Condition photographique")
    ax.set_ylabel("Exactitude")
    ax.tick_params(axis="x", rotation=30)
    _finish(fig, path, experiment, seed, date_text)
    return True


def plot_timing(rows: list[dict[str, Any]], path: Path, experiment: str,
                seed: int, date_text: str, ensemble: str) -> None:
    """Trace le temps mesuré pour chaque photo et annote moyenne et médiane."""
    times = [float(row["time_ms"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    if times:
        ax.plot(range(1, len(times) + 1), times, marker="o", linestyle="none", markersize=3,
                color=COLORS["bleu"], label="Temps par photo")
        mean, median = float(np.mean(times)), float(np.median(times))
        ax.axhline(mean, color=COLORS["orange"], linestyle="--", label=f"Moyenne = {mean:.2f} ms")
        ax.axhline(median, color=COLORS["vert"], linestyle=":", label=f"Médiane = {median:.2f} ms")
    else:
        ax.text(0.5, 0.5, "Aucune photo évaluée", transform=ax.transAxes, ha="center")
    ax.set_title(f"Temps de traitement par photo — {ensemble} (N = {len(times)})")
    ax.set_xlabel("Photo évaluée (ordre du parcours)")
    ax.set_ylabel("Temps (ms)")
    if times:
        ax.legend(loc="best")
    _finish(fig, path, experiment, seed, date_text)


def plot_match_examples(rows: list[dict[str, Any]], reference_index: dict[str, list[Any]],
                        cfg: dict[str, Any], draw_example, path: Path, experiment: str, seed: int,
                        date_text: str, ensemble: str) -> list[str]:
    """Montre succès, confusion, faux rejet et faux positif ; indisponibles sont explicités."""
    categories = [
        ("Succès", lambda row: row["true_label"] != "autres" and row["predicted_value"] == row["true_label"]),
        ("Confusion entre valeurs", lambda row: row["true_label"] != "autres" and
         row["predicted_value"] not in {row["true_label"], "billet non reconnu"}),
        ("Faux rejet", lambda row: row["true_label"] != "autres" and row["predicted_value"] == "billet non reconnu"),
        ("Faux positif sur sans-billet", lambda row: row["true_label"] == "autres" and
         row["predicted_value"] != "billet non reconnu"),
    ]
    lookup = {str(reference.path): reference for group in reference_index.values() for reference in group}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    notes: list[str] = []
    for ax, (title, predicate) in zip(axes.ravel(), categories):
        candidates = [row for row in rows if predicate(row)]
        if not candidates:
            ax.text(0.5, 0.5, "Aucun exemple dans cet ensemble", ha="center", va="center", wrap=True)
            ax.set_title(title)
            ax.axis("off")
            notes.append(f"{title} : aucun exemple disponible dans {ensemble}.")
            continue
        row = candidates[0]
        reference = lookup.get(row.get("best_reference_path", ""))
        if reference is None:
            ax.text(0.5, 0.5, "Référence indisponible", ha="center", va="center")
            ax.axis("off")
            continue
        if draw_example is None:
            ax.text(0.5, 0.5, "Rendu des appariements non fourni", ha="center", va="center")
            ax.axis("off")
            continue
        visual = draw_example(Path(row["path"]), reference, cfg)
        if visual is None:
            ax.text(0.5, 0.5, "Photo illisible", ha="center", va="center")
            ax.axis("off")
            continue
        ax.imshow(visual)
        ax.set_title(
            f"{title}\nVraie : {row['true_label']} | Prédite : {row['predicted_value']} | "
            f"Score : {row['score']} inliers | Temps : {row['time_ms']:.2f} ms", fontsize=9
        )
        ax.axis("off")
        notes.append(f"{title} : {Path(row['path']).name}, référence {row['best_reference']}.")
    fig.suptitle(f"Exemples d'appariement ORB — {ensemble} (N = {len(rows)})")
    _finish(fig, path, experiment, seed, date_text)
    return notes


def generate_all_plots(rows: list[dict[str, Any]], labels: list[str], result_dir: Path,
                       experiment: str, seed: int, date_text: str, ensemble: str,
                       threshold: int | None, reference_index: dict[str, list[Any]],
                       cfg: dict[str, Any], raw_validation: list[dict[str, Any]] | None = None,
                       calibration: dict[str, Any] | None = None, draw_example=None) -> list[str]:
    """Génère toutes les figures rapportées dans figures/INDEX.md."""
    figures_dir = result_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{experiment}_{ensemble}"
    figure_notes = []
    jobs = [
        ("matrice de confusion", lambda p: plot_confusion(rows, labels, p, experiment, seed, date_text, ensemble),
         f"{prefix}_matrice_confusion.png"),
        ("distribution des scores", lambda p: plot_score_distribution(rows, threshold, p, experiment, seed, date_text, ensemble),
         f"{prefix}_distribution_scores.png"),
        ("temps de traitement", lambda p: plot_timing(rows, p, experiment, seed, date_text, ensemble),
         f"{prefix}_temps_traitement.png"),
    ]
    for description, draw, filename in jobs:
        draw(figures_dir / filename)
        figure_notes.append(f"- `{filename}` : {description} pour l'ensemble {ensemble} (N={len(rows)}).")
    if ensemble == "validation":
        filename = f"{prefix}_calibration_seuil.png"
        plot_threshold_curve(rows if raw_validation is None else raw_validation, calibration or {},
                             figures_dir / filename, experiment, seed, date_text)
        figure_notes.append(f"- `{filename}` : exactitude billets et rejet correct selon le seuil validation.")
    condition_name = f"{prefix}_exactitude_conditions.png"
    if plot_conditions(rows, figures_dir / condition_name, experiment, seed, date_text, ensemble):
        figure_notes.append(f"- `{condition_name}` : exactitude par condition avec les effectifs.")
    else:
        figure_notes.append("- Figure par condition ignorée : aucun `conditions.csv` avec conditions renseignées.")
    filename = f"{prefix}_exemples_appariement.png"
    example_notes = plot_match_examples(rows, reference_index, cfg, draw_example, figures_dir / filename,
                                        experiment, seed, date_text, ensemble)
    figure_notes.append(f"- `{filename}` : appariements ORB illustrés. " + " ".join(example_notes))
    (figures_dir / "INDEX.md").write_text("# Index des figures\n\n" + "\n".join(figure_notes) + "\n", encoding="utf-8")
    return figure_notes
