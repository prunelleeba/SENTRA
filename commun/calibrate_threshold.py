"""Calibration du rejet à partir des scores calculés sur validation uniquement."""

from __future__ import annotations

from typing import Any


def choose_threshold(raw_predictions: list[dict[str, Any]]) -> dict[str, Any]: #choisit le seuil de rejet optimal en maximisant la moyenne de l'exactitude sur les billets et du taux de rejet correct, en utilisant uniquement les prédictions brutes sur l'ensemble de validation
    """Maximise la moyenne exactitude-billets/rejet-correct sans relancer les prédictions."""
    bill_rows = [row for row in raw_predictions if row["true_label"] != "autres"]
    negative_rows = [row for row in raw_predictions if row["true_label"] == "autres"]
    if not bill_rows or not negative_rows:
        missing = []
        if not bill_rows:
            missing.append("photos avec billet")
        if not negative_rows:
            missing.append("photos sans billet (dossier `aucun` ou `autres`)")
        return {
            "status": "impossible",
            "threshold": None,
            "objective": None,
            "rule": "moyenne de l'exactitude sur billets et du rejet correct",
            "reason": "Calibration impossible : validation ne contient pas de " + " et ".join(missing) + ".",
            "candidate_count": 0,
        }

    scores = sorted({int(row["score"]) for row in raw_predictions})
    candidates = sorted(set(scores + [max(scores) + 1]))
    best: tuple[float, int, float, float] | None = None
    for threshold in candidates:
        correct_bills = sum(
            row["candidate_value"] == row["true_label"] and int(row["score"]) >= threshold
            for row in bill_rows
        )
        correct_rejects = sum(int(row["score"]) < threshold for row in negative_rows)
        bill_accuracy = correct_bills / len(bill_rows)
        correct_rejection = correct_rejects / len(negative_rows)
        objective = (bill_accuracy + correct_rejection) / 2.0
        candidate = (objective, threshold, bill_accuracy, correct_rejection)
        if best is None or candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] > best[1]):
            best = candidate
    assert best is not None
    return {
        "status": "calibrated",
        "threshold": int(best[1]),
        "objective": float(best[0]),
        "bill_accuracy": float(best[2]),
        "correct_rejection_rate": float(best[3]),
        "rule": "moyenne de l'exactitude sur billets et du rejet correct ; égalité départagée par le seuil supérieur",
        "candidate_count": len(candidates),
        "validation_count": len(raw_predictions),
        "bill_count": len(bill_rows),
        "negative_count": len(negative_rows),
    }
