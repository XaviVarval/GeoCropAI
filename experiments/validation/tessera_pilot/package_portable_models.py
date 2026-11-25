#!/usr/bin/env python3
"""Package the verified TESSERA pilot XGBoost models for GeoCrop Studio."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


MODEL_SPECS = {
    "tessera_128": {
        "name": "Cerezo · TESSERA 128 · v1.1 dClimate 2024",
        "feature_contract": "cerezo_tessera_v1_1_dclimate_2024_128_v1",
    },
    "combined_188": {
        "name": "Cerezo · Sentinel 1/2 + TESSERA · 188 · 2024",
        "feature_contract": "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_one(name: str, spec: dict, results_dir: Path, output_dir: Path, metrics: dict) -> Path:
    model_path = results_dir / "models" / f"{name}.json"
    threshold_path = results_dir / "models" / f"{name}_threshold.json"
    if not model_path.is_file() or not threshold_path.is_file():
        raise FileNotFoundError(f"Faltan el modelo o su threshold para {name}.")
    threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    result = next((item for item in metrics["models"] if item["model"] == name), None)
    if result is None:
        raise ValueError(f"El informe no contiene métricas para {name}.")
    feature_names = threshold_data.get("feature_names")
    count = 128 if name == "tessera_128" else 188
    if not isinstance(feature_names, list) or len(feature_names) != count:
        raise ValueError(f"El modelo {name} no tiene el contrato de {count} features esperado.")
    expected_tail = [f"TESSERA_{index:03d}" for index in range(1, 129)]
    if [str(item).casefold() for item in feature_names[-128:]] != [item.casefold() for item in expected_tail]:
        raise ValueError(f"El modelo {name} no contiene las 128 features Tessera en su orden esperado.")

    external = result["external_parcel_metrics"]
    manifest = {
        "format": "geocropai-portable-model",
        "schema_version": 1,
        "name": spec["name"],
        "description": (
            "Modelo candidato del piloto espacial de cerezo 2024. La validación externa "
            "es de una región y no mide exactitud de raster completo."
        ),
        "algorithm_id": "xgboost",
        "model_format": "xgboost_json",
        "model_member": "model.json",
        "model_sha256": sha256(model_path),
        "feature_contract": spec["feature_contract"],
        "feature_names": feature_names,
        "classification_mode": "binary",
        "classes": [0, 1],
        "positive_class_label": 1,
        "threshold": float(threshold_data["threshold"]),
        "training_feature_quantiles": {},
        "reported_metrics": {
            "validation": "independent spatial holdout · SECTOR_OHIGGINS · 2024",
            "external_parcels": int(result["external_parcels"]),
            "precision": float(external["precision"]),
            "recall": float(external["recall"]),
            "f1": float(external["f1"]),
            "average_precision": float(external["average_precision"]),
            "specificity": float(external["specificity"]),
            "false_positive_rate": float(external["false_positive_rate"]),
            "brier_score": float(external["brier_score"]),
        },
        "reported_metrics_source": "GeoCropAI TESSERA cherry pilot, external spatial holdout 2024",
        "tessera_dataset_version": "1.1-dclimate",
        "tessera_year": 2024,
        "provisional": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.geocrop.zip"
    if output_path.exists():
        raise FileExistsError(f"El paquete ya existe: {output_path}")
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        bundle.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
        bundle.write(model_path, arcname="model.json")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    metrics_path = args.results_dir / "tessera_pilot_metrics.json"
    if not metrics_path.is_file():
        parser.error("No se encuentra tessera_pilot_metrics.json en --results-dir.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for name, spec in MODEL_SPECS.items():
        output_path = package_one(name, spec, args.results_dir, args.output_dir, metrics)
        print(f"CREATED {output_path} ({output_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
