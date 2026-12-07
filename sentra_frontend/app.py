"""Flask app serving the SENTRA prototype and its ORB prediction API."""

from __future__ import annotations

import json
import logging
import base64
import csv
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import cv2
from flask import Flask, jsonify, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
HTML_FILE = "SENTRA_prototype_Dribbble_colors.html"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# The existing prototype uses relative paths for its logo and specimen images.
# Serving the frontend directory at the site root preserves those paths.
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["JSON_AS_ASCII"] = False

_reference_indexes = OrderedDict()
_reference_lock = Lock()


def _config() -> dict:
    from baseline.run import make_config

    return make_config()


def _latest_threshold() -> int | None:
    cfg = _config()
    results_root = Path(cfg["results_root"])
    result_dirs = sorted(
        (path for path in results_root.glob(f"{cfg['experiment_name']}_*") if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    for result_dir in result_dirs:
        threshold_file = result_dir / "seuil.json"
        if not threshold_file.is_file():
            continue
        try:
            with threshold_file.open(encoding="utf-8") as stream:
                threshold = json.load(stream).get("threshold")
            return int(threshold) if threshold is not None else None
        except (OSError, ValueError, TypeError):
            app.logger.warning("Seuil illisible dans %s", threshold_file)
    return None


def _parse_parameters(raw: str | None = None) -> dict:
    raw = request.form.get("parameters", "{}") if raw is None else raw
    try:
        supplied = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Les paramètres reçus ne sont pas un JSON valide.") from error
    if not isinstance(supplied, dict):
        raise ValueError("Les paramètres doivent être un objet JSON.")

    specifications = {
        "max_image_side": (int, 400, 2000),
        "orb_nfeatures": (int, 200, 5000),
        "orb_scale_factor": (float, 1.05, 1.8),
        "orb_nlevels": (int, 3, 16),
        "ratio_test": (float, 0.5, 0.95),
        "min_matches": (int, 4, 20),
        "ransac_reprojection_threshold": (float, 1.0, 15.0),
        "rejection_threshold": (int, 0, 5000),
    }
    parsed = {}
    for name, value in supplied.items():
        if name not in specifications:
            raise ValueError(f"Paramètre inconnu : {name}.")
        converter, minimum, maximum = specifications[name]
        if isinstance(value, bool):
            raise ValueError(f"Valeur invalide pour {name}.")
        try:
            converted = converter(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Valeur invalide pour {name}.") from error
        if isinstance(value, float) and converter is int and not value.is_integer():
            raise ValueError(f"{name} doit être un nombre entier.")
        if not minimum <= converted <= maximum:
            raise ValueError(f"{name} doit être compris entre {minimum} et {maximum}.")
        parsed[name] = converted
    return parsed


def _get_reference_index(cfg):
    from baseline.pipeline import build_reference_index

    key = tuple(cfg[name] for name in (
        "max_image_side", "orb_nfeatures", "orb_scale_factor", "orb_nlevels"
    ))
    with _reference_lock:
        if key not in _reference_indexes:
            _reference_indexes[key] = build_reference_index(cfg)
        _reference_indexes.move_to_end(key)
        while len(_reference_indexes) > 2:
            _reference_indexes.popitem(last=False)
        return _reference_indexes[key]


def _image_data_url(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise RuntimeError("Impossible de créer l'aperçu d'une étape du pipeline.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _request_config():
    cfg = _config()
    parameters = _parse_parameters()
    cfg.update(parameters)
    if "rejection_threshold" not in parameters:
        cfg["rejection_threshold"] = _latest_threshold()
    return cfg


def _latest_result_dir():
    cfg = _config()
    results_root = Path(cfg["results_root"])
    result_dirs = sorted(
        (path for path in results_root.glob(f"{cfg['experiment_name']}_*") if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    return next((path for path in result_dirs if (path / "metrics.json").is_file()), None)


def _read_latest_metrics():
    result_dir = _latest_result_dir()
    if result_dir is None:
        return None
    with (result_dir / "metrics.json").open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    matrix = {}
    prediction_file = result_dir / "predictions_test.csv"
    if prediction_file.is_file():
        with prediction_file.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                actual = "autres" if row["valeur_vraie"] == "autres" else row["valeur_vraie"]
                predicted = row["valeur_predite"]
                matrix.setdefault(actual, {})[predicted] = matrix.setdefault(actual, {}).get(predicted, 0) + 1
    config_file = result_dir / "config.json"
    config = {}
    if config_file.is_file():
        with config_file.open(encoding="utf-8") as stream:
            config = json.load(stream)
    return {"run_id": result_dir.name, "metrics": metrics, "confusion_matrix": matrix, "config": config}


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, HTML_FILE)


@app.get("/api/health")
def health():
    try:
        reference_index = _get_reference_index(_config())
        reference_count = sum(len(group) for group in reference_index.values())
        return jsonify({"ok": True, "reference_images": reference_count, "threshold": _latest_threshold()})
    except (FileNotFoundError, RuntimeError, OSError) as error:
        app.logger.exception("Le backend SENTRA n'est pas prêt")
        return jsonify({"ok": False, "error": str(error)}), 503


@app.get("/api/metrics")
def latest_metrics():
    try:
        data = _read_latest_metrics()
    except (OSError, ValueError, TypeError) as error:
        app.logger.exception("Impossible de lire les métriques enregistrées")
        return jsonify({"ok": False, "error": str(error)}), 500
    if data is None:
        return jsonify({"ok": False, "error": "Aucune évaluation complète n'est enregistrée."}), 404
    return jsonify({"ok": True, **data})


@app.post("/api/evaluate")
def evaluate_dataset():
    """Run one full benchmark; calibration uses validation before final test metrics."""
    try:
        payload = request.get_json(silent=True) or {}
        parameters = _parse_parameters(json.dumps(payload.get("parameters", {})))
        # The benchmark calibrates its own rejection threshold on validation.
        parameters.pop("rejection_threshold", None)
        from baseline.run import run_experiment

        result = run_experiment(parameters)
    except ValueError as error:
        return jsonify({"ok": False, "error": str(error)}), 400
    except (FileNotFoundError, RuntimeError, OSError) as error:
        app.logger.exception("L'évaluation complète a échoué")
        return jsonify({"ok": False, "error": f"Évaluation impossible : {error}"}), 503
    except Exception:
        app.logger.exception("Erreur inattendue pendant l'évaluation complète")
        return jsonify({"ok": False, "error": "Une erreur est survenue pendant l'évaluation complète."}), 500
    return jsonify({"ok": True, **result})

#vérifie le fichier et ses paramètres, puis appelle analyze_image

@app.post("/api/predict")
def predict_image():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"ok": False, "error": "Choisis une image avant de lancer la reconnaissance."}), 400

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify({"ok": False, "error": "Format non pris en charge. Utilise JPG, PNG, WEBP, BMP ou TIFF."}), 400

    try:
        cfg = _request_config()
        if not request.form.get("parameters"):
            cfg["rejection_threshold"] = _latest_threshold()
        with tempfile.NamedTemporaryFile(suffix=suffix) as temporary:
            uploaded.save(temporary.name)
            image = cv2.imread(temporary.name, cv2.IMREAD_COLOR)
            if image is None:
                return jsonify({"ok": False, "error": "Le fichier reçu ne contient pas une image lisible."}), 400
            from baseline.pipeline import analyze_image

            result = analyze_image(temporary.name, cfg, _get_reference_index(cfg))
        preview_images = {
            name: _image_data_url(image)
            for name, image in result.pop("preview_images").items()
        }
    except ValueError as error:
        return jsonify({"ok": False, "error": str(error)}), 400
    except (FileNotFoundError, RuntimeError, OSError) as error:
        app.logger.exception("La prédiction SENTRA a échoué")
        return jsonify({"ok": False, "error": f"Le moteur de reconnaissance n'est pas prêt : {error}"}), 503
    except Exception:
        app.logger.exception("Erreur inattendue pendant la prédiction SENTRA")
        return jsonify({"ok": False, "error": "Une erreur est survenue pendant l'analyse de l'image."}), 500

    scores = result.get("scores_by_value") or {}
    candidate = min(scores, key=lambda label: (-scores[label], label)) if scores else None
    result["scores_by_value"] = scores
    result["candidate_value"] = candidate
    result["preview_images"] = preview_images
    result["parameters"] = {key: cfg[key] for key in (
        "max_image_side", "orb_nfeatures", "orb_scale_factor", "orb_nlevels",
        "ratio_test", "min_matches", "ransac_reprojection_threshold", "rejection_threshold",
    )}
    result["ok"] = True
    return jsonify(result)


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify({"ok": False, "error": "Image trop volumineuse (maximum 20 Mo)."}), 413


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=5000, debug=False)
