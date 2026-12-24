#!/usr/bin/env python3
"""Convert trusted GeoCrop/legacy pickle checkpoints into a portable ZIP bundle.

Only run this local utility on model files you trust. Pickle is executable data;
the Studio API intentionally accepts the generated native-format bundle instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.safe_pickle import safe_pickle_load
from src.models.portable import CHERRY_FEATURE_CONTRACT, FEATURE_CONTRACTS
from src.models.feature_contracts import WORLDVIEW3_VNIR_MULTI8, WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _algorithm_for(estimator: Any, declared: str | None = None) -> str:
    module = estimator.__class__.__module__.lower()
    name = estimator.__class__.__name__.lower()
    if declared in {"random_forest", "xgboost", "lightgbm", "catboost"}:
        return declared
    if "xgboost" in module or "xgbclassifier" in name:
        return "xgboost"
    if "catboost" in module or "catboostclassifier" in name:
        return "catboost"
    if "lightgbm" in module or "lgbmclassifier" in name:
        return "lightgbm"
    if "randomforestclassifier" in name:
        return "random_forest"
    raise ValueError(f"Algoritmo no soportado para bundle portable: {estimator.__class__.__name__}")


def _serialize_random_forest(estimator: Any, output_path: Path) -> None:
    trees = []
    for classifier in np.asarray(estimator.estimators_, dtype=object).reshape(-1):
        tree = classifier.tree_
        trees.append(
            {
                "children_left": tree.children_left.astype(int).tolist(),
                "children_right": tree.children_right.astype(int).tolist(),
                "feature": tree.feature.astype(int).tolist(),
                "threshold": tree.threshold.astype(float).tolist(),
                "values": tree.value[:, 0, :].astype(float).tolist(),
            }
        )
    document = {
        "format": "geocropai-random-forest-v1",
        "classes": [_plain(value) for value in estimator.classes_],
        "trees": trees,
    }
    output_path.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")


def export_bundle(
    model_path: Path,
    output_path: Path,
    *,
    variables_path: Path | None = None,
    threshold_path: Path | None = None,
    display_name: str | None = None,
    metrics_path: Path | None = None,
    feature_contract: str | None = None,
    classification_mode: str | None = None,
    class_names: list[str] | None = None,
) -> Path:
    """Export a trusted fitted estimator and its feature/threshold sidecars."""

    loaded = safe_pickle_load(model_path)
    model_data = loaded if isinstance(loaded, dict) and "model" in loaded else {}
    estimator = model_data.get("model", loaded)
    names = model_data.get("feature_names")
    if names is None or len(names) == 0:
        names = getattr(estimator, "feature_names_in_", None)
    if names is None or len(names) == 0:
        names = getattr(estimator, "feature_names", None)
    if (names is None or len(names) == 0) and variables_path is not None:
        names = safe_pickle_load(variables_path)
    if isinstance(names, np.ndarray):
        names = names.tolist()
    contract = feature_contract if feature_contract is not None else model_data.get("feature_contract")
    # Historical checkpoints with 50 features were exported under this
    # contract before a metadata field existed. Never infer the new 60-band
    # recipe from its length.
    if contract is None and isinstance(names, (list, tuple)) and len(names) == 50:
        contract = CHERRY_FEATURE_CONTRACT
    if not isinstance(contract, str) or contract not in FEATURE_CONTRACTS:
        raise ValueError("feature_contract debe declarar explícitamente un perfil portable soportado")
    if not isinstance(names, (list, tuple)) or len(names) != FEATURE_CONTRACTS[contract]:
        raise ValueError("Las features no coinciden con feature_contract; declare explícitamente el perfil de 60 bandas")
    feature_names = [str(name).strip() for name in names]
    if (
        any(not name for name in feature_names)
        or len(set(feature_names)) != len(feature_names)
        or len({name.casefold() for name in feature_names}) != len(feature_names)
    ):
        raise ValueError("Los nombres de features deben ser únicos incluso al ignorar mayúsculas")
    if contract == WORLDVIEW3_VNIR_MULTI8 and tuple(feature_names) != WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES:
        raise ValueError(
            "El contrato WV-3 VNIR Multi-8 requiere las ocho bandas canónicas en su orden exacto."
        )

    algorithm = _algorithm_for(estimator, model_data.get("model_type"))
    threshold = model_data.get("decision_threshold", 0.5)
    if threshold_path is not None:
        threshold = safe_pickle_load(threshold_path)
    if isinstance(threshold, dict):
        threshold = threshold.get("threshold", threshold.get("decision_threshold"))
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("El threshold debe ser un número finito entre 0 y 1")
    classes = [_plain(value) for value in getattr(estimator, "classes_", [])]
    mode = classification_mode if classification_mode is not None else model_data.get("classification_mode", "binary")
    positive_label = model_data.get("positive_class_label", 1)
    if mode == "binary":
        if len(classes) != 2 or positive_label not in classes:
            raise ValueError("El clasificador binario debe declarar dos clases y una clase positiva válida")
        class_names = class_names if class_names is not None else model_data.get("class_names")
        if class_names is not None and (
            not isinstance(class_names, list) or len(class_names) != 2
            or any(not isinstance(name, str) or not name.strip() or len(name) > 160 for name in class_names)
            or len(set(class_names)) != len(class_names)
        ):
            raise ValueError("Los nombres de clase binarios deben ser dos etiquetas únicas y alineadas con classes_")
    elif mode == "multiclass":
        class_names = class_names if class_names is not None else model_data.get("class_names")
        if (not 2 <= len(classes) <= 256
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in classes)
            or any(a >= b for a, b in zip(classes, classes[1:]))
            or not isinstance(class_names, list) or len(class_names) != len(classes)
            or any(not isinstance(x, str) or not x.strip() or len(x) > 160 for x in class_names)
            or len(set(class_names)) != len(class_names)):
            raise ValueError("El modelo multiclase requiere classes_ numéricas ordenadas y class_names únicos alineados")
    else:
        raise ValueError("classification_mode no soportado")
    quantiles = model_data.get("training_feature_quantiles", {})
    if not isinstance(quantiles, dict):
        quantiles = {}

    if algorithm == "random_forest":
        model_format = "random_forest_json"
        member_name = "model.rf.json"
    elif algorithm == "xgboost":
        model_format = "xgboost_json"
        member_name = "model.json"
    elif algorithm == "lightgbm":
        model_format = "lightgbm_text"
        member_name = "model.txt"
    else:
        model_format = "catboost_cbm"
        member_name = "model.cbm"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="geocrop-export-") as directory:
        native_path = Path(directory) / member_name
        if algorithm == "random_forest":
            _serialize_random_forest(estimator, native_path)
        elif algorithm == "xgboost":
            estimator.save_model(str(native_path))
        elif algorithm == "lightgbm":
            booster = estimator if estimator.__class__.__name__ == "Booster" else estimator.booster_
            booster.save_model(str(native_path))
        else:
            estimator.save_model(str(native_path), format="cbm")

        digest_builder = hashlib.sha256()
        with native_path.open("rb") as model_file:
            while chunk := model_file.read(1024 * 1024):
                digest_builder.update(chunk)
        digest = digest_builder.hexdigest()
        manifest: dict[str, Any] = {
            "format": "geocropai-portable-model",
            "schema_version": 1,
            "feature_contract": contract,
            "name": display_name or model_path.stem,
            "algorithm_id": algorithm,
            "model_format": model_format,
            "model_member": member_name,
            "model_sha256": digest,
            "feature_names": feature_names,
            "classes": classes,
            "threshold": float(threshold),
            "training_feature_quantiles": quantiles,
            "source": "trusted_local_conversion",
        }
        if mode == "multiclass":
            manifest["classification_mode"] = mode
            manifest["class_names"] = class_names
        else:
            manifest["positive_class_label"] = _plain(positive_label)
            if class_names is not None:
                manifest["class_names"] = class_names
        if metrics_path is not None:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(metrics, dict):
                raise ValueError("El reporte de métricas debe ser un objeto JSON")
            manifest["reported_metrics"] = metrics
            manifest["reported_metrics_source"] = metrics_path.name

        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, allow_nan=False))
            archive.write(native_path, member_name)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convierte un modelo GeoCrop trusted a ZIP portable para subir a GeoCrop Studio.")
    parser.add_argument("--model", type=Path, required=True, help="Checkpoint .pkl de confianza")
    parser.add_argument("--variables", type=Path, help="Sidecar variables.pkl para checkpoints legacy")
    parser.add_argument("--threshold", type=Path, help="Sidecar threshold.pkl para checkpoints legacy")
    parser.add_argument("--metrics", type=Path, help="Reporte JSON opcional de métricas")
    parser.add_argument("--name", help="Nombre visible del modelo")
    parser.add_argument("--feature-contract", choices=list(FEATURE_CONTRACTS), help="Perfil explícito de bandas")
    parser.add_argument("--classification-mode", choices=["binary", "multiclass"], help="Modo explícito de clasificación")
    parser.add_argument("--class-names", type=Path, help="JSON con nombres ordenados como estimator.classes_")
    parser.add_argument("--output", type=Path, required=True, help="Ruta de salida .zip")
    args = parser.parse_args()
    names = json.loads(args.class_names.read_text(encoding="utf-8")) if args.class_names else None
    print(export_bundle(args.model, args.output, variables_path=args.variables, threshold_path=args.threshold, display_name=args.name, metrics_path=args.metrics, feature_contract=args.feature_contract, classification_mode=args.classification_mode, class_names=names))


if __name__ == "__main__":
    main()
