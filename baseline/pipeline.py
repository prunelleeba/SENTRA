"""Étapes indépendantes du système ORB ; `predict` est appelée par la CLI et l'évaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from commun.data_utils import list_images


@dataclass
class FeatureImage:
    """Image de référence prétraitée avec ses points et descripteurs calculés une fois."""

    path: Path
    label: str
    gray: np.ndarray
    keypoints: list[Any]
    descriptors: np.ndarray | None


def create_detector(cfg: dict[str, Any]):
    """Crée le détecteur demandé dans la configuration ou signale une méthode non implémentée."""
    name = str(cfg["detector"]).lower()
    if name == "orb":
        return cv2.ORB_create(
            nfeatures=int(cfg["orb_nfeatures"]),
            scaleFactor=float(cfg["orb_scale_factor"]),
            nlevels=int(cfg["orb_nlevels"]),
        )
    if name in {"sift", "akaze"}:
        raise NotImplementedError(
            f"Le détecteur {name.upper()} n'est pas implémenté dans la baseline ; seul ORB est disponible."
        )
    raise ValueError("Détecteur inconnu. Choisir parmi : orb, sift, akaze.")


def prepare_image(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Convertit en niveaux de gris et réduit l'image si son côté maximal dépasse le paramètre."""
    if image is None:
        raise ValueError("Impossible de préparer une image vide.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    max_side = int(cfg["max_image_side"])
    height, width = gray.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)
    return gray


def extract_features(gray: np.ndarray, cfg: dict[str, Any]):
    """Extrait les points clés et descripteurs de l'image en niveaux de gris."""
    detector = create_detector(cfg)
    return detector.detectAndCompute(gray, None)


def build_reference_index(cfg: dict[str, Any]) -> dict[str, list[FeatureImage]]:
    """Charge et décrit une seule fois toutes les images de `references/<valeur>/`."""
    references: dict[str, list[FeatureImage]] = {}
    for sample in list_images(Path(cfg["dataset_root"]), "references"):
        image = cv2.imread(str(sample.path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Attention : image de référence illisible, ignorée : {sample.path.name}")
            continue
        gray = prepare_image(image, cfg)
        keypoints, descriptors = extract_features(gray, cfg)
        references.setdefault(sample.label, []).append(
            FeatureImage(sample.path, sample.label, gray, keypoints or [], descriptors)
        )
    if not references:
        raise RuntimeError("Aucune image de référence lisible n'a été trouvée.")
    return references


def match_descriptors(query_descriptors: np.ndarray | None, reference_descriptors: np.ndarray | None,
                      ratio_test: float) -> list[Any]:
    """Apparie les deux voisins ORB et conserve ceux qui passent le test du ratio de Lowe."""
    if query_descriptors is None or reference_descriptors is None:
        return []
    if len(query_descriptors) < 2 or len(reference_descriptors) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
    # Le ratio écarte les points dont le meilleur appariement est presque aussi ambigu que le second.
    return [best for best, second in pairs if best.distance < ratio_test * second.distance]


def verify_geometry(query_keypoints: list[Any], reference_keypoints: list[Any],
                    good_matches: list[Any], cfg: dict[str, Any]):
    """Estime une homographie RANSAC pour écarter les appariements isolés incohérents.

    Les correspondances compatibles avec la transformation estimée sont des inliers ; leur
    nombre sert de score de ressemblance géométrique entre la photo et la référence.
    """
    if len(good_matches) < int(cfg["min_matches"]):
        return 0, []
    query_points = np.float32([query_keypoints[match.queryIdx].pt for match in good_matches])
    reference_points = np.float32([reference_keypoints[match.trainIdx].pt for match in good_matches])
    cv2.setRNGSeed(int(cfg["random_seed"]))
    _, mask = cv2.findHomography(
        query_points, reference_points, cv2.RANSAC, float(cfg["ransac_reprojection_threshold"])
    )
    if mask is None:
        return 0, []
    inlier_matches = [match for match, is_inlier in zip(good_matches, mask.ravel()) if is_inlier]
    return len(inlier_matches), inlier_matches


def _best_candidate(query_keypoints: list[Any], query_descriptors: np.ndarray | None,
                    reference_index: dict[str, list[FeatureImage]], cfg: dict[str, Any]):
    """Compare la photo à toutes les références et garde le meilleur score d'inliers par valeur."""
    score_by_value: dict[str, int] = {}
    best_reference: FeatureImage | None = None
    best_inliers: list[Any] = []
    best_score = -1
    for label in sorted(reference_index):
        score_by_value[label] = 0
        for reference in reference_index[label]:
            matches = match_descriptors(query_descriptors, reference.descriptors, float(cfg["ratio_test"]))
            score, inliers = verify_geometry(query_keypoints, reference.keypoints, matches, cfg)
            score_by_value[label] = max(score_by_value[label], score)
            if score > best_score:
                best_score = score
                best_reference = reference
                best_inliers = inliers
    if best_score < 0:
        best_score = 0
    return score_by_value, best_score, best_reference, best_inliers


def predict(image_path: str | Path, cfg: dict[str, Any],
            reference_index: dict[str, list[FeatureImage]]) -> dict[str, Any]:
    """Prédit une valeur ou le rejet ; le temps inclut lecture, traitement, comparaison et décision."""
    started = perf_counter()
    image_path = Path(image_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        elapsed_ms = (perf_counter() - started) * 1000.0
        return {
            "value": "billet non reconnu", "score": 0, "best_reference": "",
            "scores_by_value": {}, "time_ms": elapsed_ms, "best_reference_path": None,
            "best_inlier_matches": [],
        }
    gray = prepare_image(image, cfg)
    keypoints, descriptors = extract_features(gray, cfg)
    keypoints = keypoints or []
    scores, score, reference, inliers = _best_candidate(keypoints, descriptors, reference_index, cfg)
    best_label = min(scores, key=lambda label: (-scores[label], label))
    threshold = cfg.get("rejection_threshold")
    value = "billet non reconnu" if threshold is not None and score < int(threshold) else best_label
    elapsed_ms = (perf_counter() - started) * 1000.0
    return {
        "value": value,
        "score": score,
        "best_reference": reference.path.name if reference else "",
        "scores_by_value": scores,
        "time_ms": elapsed_ms,
        "best_reference_path": reference.path if reference else None,
        "best_inlier_matches": inliers,
    }


def draw_inlier_example(image_path: Path, reference: FeatureImage, cfg: dict[str, Any]) -> np.ndarray | None:
    """Construit une vue de correspondances inliers pour l'illustration qualitative du rapport."""
    query_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if query_bgr is None:
        return None
    query_gray = prepare_image(query_bgr, cfg)
    query_keypoints, query_descriptors = extract_features(query_gray, cfg)
    query_keypoints = query_keypoints or []
    matches = match_descriptors(query_descriptors, reference.descriptors, float(cfg["ratio_test"]))
    _, inliers = verify_geometry(query_keypoints, reference.keypoints, matches, cfg)
    canvas = cv2.drawMatches(
        query_gray, query_keypoints, reference.gray, reference.keypoints, inliers, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
