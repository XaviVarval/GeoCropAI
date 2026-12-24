"""Build a repeatable, GeoCrop Studio-compatible WV-3 research demonstrator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.spectral.wv3_matros_similarity import DATASET_OUT, WV3_VNIR_BANDS
from experiments.spectral.wv3_scene_similarity import create_scene_similarity_map

ROOT = Path(__file__).resolve().parents[3]
STUDIO_DATASET_NAME = "wv3_cannabis_other_species_vnir8_studio.csv"
MODEL_NAME = "wv3_cannabis_cross_study_demo.pkl"
TRAINING_REPORT_NAME = "training_report.json"
CLASS_NAMES = ["Otras especies (Montesinho)", "Cannabis sativa (Matros)"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_studio_training_csv(source_path: Path, output_path: Path) -> dict[str, Any]:
    """Convert the audited leaf table to the generic CSV Studio already accepts."""
    source_path = Path(source_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite the Studio dataset: {output_path}")
    frame = pd.read_csv(source_path)
    required = {"biological_group_id", "is_cannabis", *WV3_VNIR_BANDS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"La tabla espectral auditada no contiene columnas requeridas: {missing}")
    if frame.empty or frame["biological_group_id"].isna().any() or frame["biological_group_id"].duplicated().any():
        raise ValueError("Cada fila del dataset debe representar un grupo biológico independiente y no vacío")

    features = frame[list(WV3_VNIR_BANDS)].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any() or not np.isfinite(features.to_numpy(dtype="float64")).all():
        raise ValueError("Las ocho bandas deben contener valores numéricos completos")
    labels = pd.to_numeric(frame["is_cannabis"], errors="coerce")
    if labels.isna().any() or set(labels.astype(int).unique()) != {0, 1}:
        raise ValueError("La etiqueta debe contener exactamente las clases binarias 0 y 1")
    if not (labels == labels.astype(int)).all():
        raise ValueError("La etiqueta binaria debe usar valores enteros 0/1")

    studio = features.copy()
    studio["target"] = labels.astype("int8")
    studio["polygon_id"] = frame["biological_group_id"].astype(str)
    studio = studio[[*WV3_VNIR_BANDS, "target", "polygon_id"]]
    studio.to_csv(output_path, index=False, lineterminator="\n")
    return {
        "path": str(output_path),
        "sha256": _sha256(output_path),
        "rows": int(len(studio)),
        "features": list(WV3_VNIR_BANDS),
        "target_column": "target",
        "class_counts": {str(key): int(value) for key, value in studio["target"].value_counts().sort_index().items()},
        "group_column": "polygon_id",
        "group_count": int(studio["polygon_id"].nunique()),
    }


def train_studio_demo_model(dataset_path: Path, model_path: Path) -> dict[str, Any]:
    """Train with GeoCrop's standard trainer and persist an importable .pkl."""
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite the trained model: {model_path}")

    from src.models.train import train_model

    research_metadata = {
        "demo_only": True,
        "sensor": "WorldView-3 VNIR Multi-8",
        "feature_names": list(WV3_VNIR_BANDS),
        "radiometry": "unitless reflectance; leaf spectra are WV-3 SRF-convolved and scene input is unscaled float32 TOA reflectance",
        "class_source_confounded": True,
        "positive_source": "Matros et al. 2023 industrial-hemp leaf spectra",
        "negative_source": "Montesinho leaf spectra from 15 other taxa",
        "class_names": CLASS_NAMES,
        "class_id_to_name": {"0": CLASS_NAMES[0], "1": CLASS_NAMES[1]},
        "not_a_calibrated_probability": True,
        "not_a_legal_status_classifier": True,
    }
    metrics = train_model(
        model_type="random_forest",
        config_path=str(ROOT / "config/model_config.yaml"),
        dataset_path=str(dataset_path),
        model_output=str(model_path),
        test_size=0.25,
        target_column="target",
        auto_tune=False,
        optimize_threshold=False,
        feature_contract_metadata=research_metadata,
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
    )
    from src.models.registry import load_model
    from src.models.feature_contracts import WORLDVIEW3_VNIR_MULTI8

    model = load_model(model_path)
    if model.feature_names != list(WV3_VNIR_BANDS):
        raise ValueError("El archivo de modelo no conserva el contrato ordenado de ocho features WV-3")
    if list(np.asarray(model.model.classes_, dtype=int)) != [0, 1]:
        raise ValueError("El estimador no conserva el orden esperado de clases 0/1")
    model.positive_class_label = 1
    model.class_names = list(CLASS_NAMES)
    model.feature_contract = WORLDVIEW3_VNIR_MULTI8
    model.class_distribution = dict(metrics.get("class_distribution", {}))
    model.save(model_path)
    metrics["class_names"] = {"0": CLASS_NAMES[0], "1": CLASS_NAMES[1]}
    report = metrics.get("report")
    if isinstance(report, dict):
        report["class_names"] = {"0": CLASS_NAMES[0], "1": CLASS_NAMES[1]}
    fixed_threshold_metrics = metrics.get("metrics_threshold_050")
    if isinstance(fixed_threshold_metrics, dict):
        classification_report = fixed_threshold_metrics.get("classification_report")
        if isinstance(classification_report, str):
            fixed_threshold_metrics["classification_report"] = (
                classification_report.replace("No-Cerezo", CLASS_NAMES[0]).replace("Cerezo", CLASS_NAMES[1])
            )
    return {
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "algorithm": model.model_type,
        "feature_names": model.feature_names,
        "feature_contract": model.feature_contract,
        "decision_threshold": model.decision_threshold,
        "feature_contract_metadata": model.feature_contract_metadata,
        "metrics": metrics,
        "class_names": list(CLASS_NAMES),
        "interpretation": "Holdout interno por grupo biológico, pero las fuentes de clase difieren; no es rendimiento de detección en escena.",
    }


def run_demo(source_dataset: Path, raster_path: Path, imd_path: Path, output_dir: Path) -> dict[str, Any]:
    """Build the dataset, train through GeoCrop, and score a WV-3 scene."""
    source_dataset = Path(source_dataset)
    raster_path = Path(raster_path)
    imd_path = Path(imd_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite the existing demo directory: {output_dir}")
    output_dir.mkdir(parents=True)

    dataset_path = output_dir / STUDIO_DATASET_NAME
    model_path = output_dir / MODEL_NAME
    dataset = build_studio_training_csv(source_dataset, dataset_path)
    training = train_studio_demo_model(dataset_path, model_path)
    scene_dir = output_dir / "scene_prediction"
    scene = create_scene_similarity_map(
        raster_path,
        imd_path,
        scene_dir,
        dataset_path=source_dataset,
        model_path=model_path,
    )
    manifest = {
        "format": "geocropai-wv3-studio-demonstrator",
        "schema_version": 1,
        "status": "research_demonstration_not_validated_operational_detector",
        "dataset": dataset,
        "model": {
            "path": model_path.name,
            "sha256": training["model_sha256"],
            "algorithm": training["algorithm"],
            "feature_names": training["feature_names"],
            "class_names": training["class_names"],
            "decision_threshold": training["decision_threshold"],
            "validation_protocol": training["metrics"].get("validation_protocol"),
            "internal_metrics": training["metrics"],
            "metrics_are_cannabis_detection_estimates": False,
        },
        "scene": scene,
        "limits": [
            "All positive examples come from Matros and all negative examples from Montesinho; source is confounded with class.",
            "Both libraries contain leaf spectra, not WV-3 canopy pixels or field parcels.",
            "The local image has no independent ground-truth labels and is not confirmed as a Cannabis-positive scene.",
            "WorldView-3 SRFs are third-party provisional curves; Maxar 2018v0 GAIN/OFFSET applicability to this 2020 image is unconfirmed.",
            "TOA reflectance is not surface reflectance, and classifier class scores are not calibrated probabilities.",
            "The experiment classifies botanical similarity and cannot infer legal or illegal status.",
        ],
        "studio_replay": [
            "Upload the CSV and let Studio detect the target column 'target'.",
            "Import the provided .pkl for the exact recorded training run, or train a binary Random Forest; polygon_id keeps specimen groups together.",
            "Upload scene_prediction/wv3_toa_reflectance_for_geocrop.tif, whose eight band descriptions match the CSV features exactly.",
            "Choose the trained model and run the regular raster prediction flow.",
        ],
    }
    (output_dir / TRAINING_REPORT_NAME).write_text(
        json.dumps(training, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8",
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return {"output_dir": str(output_dir), "dataset": dataset, "training": training, "scene": scene, "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, default=DATASET_OUT)
    parser.add_argument("--raster", required=True, type=Path)
    parser.add_argument("--imd", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = run_demo(args.source_dataset, args.raster, args.imd, args.output_dir)
    print(json.dumps({
        "status": result["scene"]["status"],
        "dataset": result["dataset"],
        "metrics": {key: result["training"]["metrics"].get(key) for key in ("f1_score", "precision", "recall", "accuracy", "roc_auc")},
        "valid_pixels": result["scene"]["valid_pixel_count"],
        "classifier_score_screen_pixels": result["scene"]["cross_study_classifier_screen_pixel_count"],
        "outputs": result["scene"]["outputs"],
        "manifest": result["manifest"],
    }, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
