"""Lecture du dataset SENTRA sans modifier les fichiers d'images.

Ce module est appelé par l'évaluation et le calibrage du seuil.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NEGATIVE_DIRS = {"aucun", "autres", "sans_billet", "sans-billet"}


@dataclass(frozen=True)
class ImageSample:
    """Une image avec son étiquette dérivée du dossier qui la contient."""

    path: Path
    label: str
    condition: str | None = None


def find_dataset_root(start: Path | None = None) -> Path:
    """Retrouve `dataset/` en remontant depuis le chemin fourni ou ce fichier."""
    current = (start or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "dataset").is_dir():
            return candidate / "dataset"
    raise FileNotFoundError("Dossier dataset/ introuvable depuis le chemin de départ.")


def load_conditions(dataset_root: Path) -> dict[str, str]:
    """Lit facultativement dataset/conditions.csv (colonnes fichier, condition)."""
    conditions_path = dataset_root / "conditions.csv"
    if not conditions_path.is_file():
        return {}
    with conditions_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"fichier", "condition"}.issubset(reader.fieldnames):
            raise ValueError("conditions.csv doit contenir les colonnes fichier et condition.")
        return {
            str(row["fichier"]).replace("\\", "/"): str(row["condition"])
            for row in reader
            if row.get("fichier") and row.get("condition")
        }


def list_images(dataset_root: Path, ensemble: str) -> list[ImageSample]: #pour chaque image dans le sous-dossier de l'ensemble spécifié, crée un ImageSample avec le chemin de l'image, l'étiquette dérivée du nom du sous-dossier et la condition associée (si disponible)
    """Liste les images d'un ensemble, en prenant le nom du sous-dossier comme étiquette."""
    split_path = dataset_root / ensemble
    if not split_path.is_dir():
        raise FileNotFoundError(f"Ensemble introuvable : {split_path}")
    conditions = load_conditions(dataset_root)
    samples: list[ImageSample] = []
    for class_dir in sorted((path for path in split_path.iterdir() if path.is_dir()), key=lambda p: p.name):
        label = "autres" if class_dir.name.lower() in NEGATIVE_DIRS else class_dir.name
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                relative = image_path.relative_to(dataset_root).as_posix()
                condition = conditions.get(relative, conditions.get(image_path.name))
                samples.append(ImageSample(image_path, label, condition))
    return samples
