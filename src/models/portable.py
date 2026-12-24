"""Portable, non-pickle model bundles accepted by the multi-user API."""

from __future__ import annotations

import hashlib
import json
import math
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.models.feature_contracts import (
    WORLDVIEW3_VNIR_MULTI8,
    WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES,
)

PORTABLE_FORMAT = "geocropai-portable-model"
PORTABLE_SCHEMA_VERSION = 1
MAX_BUNDLE_BYTES = 320 * 1024 * 1024
MAX_MODEL_MEMBER_BYTES = 256 * 1024 * 1024
MAX_RF_JSON_BYTES = 128 * 1024 * 1024
MAX_FEATURES = 256
_ALLOWED_MODEL_FORMATS = {
    "random_forest_json": ("random_forest", "model.rf.json"),
    "xgboost_json": ("xgboost", "model.json"),
    "lightgbm_text": ("lightgbm", "model.txt"),
    "catboost_cbm": ("catboost", "model.cbm"),
}
CHERRY_FEATURE_CONTRACT = "cerezo_sentinel2_50_v1"
RADAR_FEATURE_CONTRACT = "cerezo_sentinel2_sentinel1_60_v1"
FEATURE_CONTRACTS = {
    CHERRY_FEATURE_CONTRACT: 50,
    RADAR_FEATURE_CONTRACT: 60,
    WORLDVIEW3_VNIR_MULTI8: len(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES),
}


def _validate_profile_feature_names(contract: str, feature_names: list[str]) -> None:
    """Fail closed for sensor profiles whose band identity and order are fixed."""
    if contract == WORLDVIEW3_VNIR_MULTI8 and tuple(feature_names) != WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES:
        raise ValueError(
            "El contrato WV-3 VNIR Multi-8 requiere WV3_Coastal, WV3_Blue, WV3_Green, "
            "WV3_Yellow, WV3_Red, WV3_RedEdge, WV3_NIR1 y WV3_NIR2 en ese orden."
        )


@dataclass
class PortableModel:
    """Prediction adapter exposing the interface used by Studio raster inference."""

    model_type: str
    estimator: Any
    feature_names: list[str]
    positive_class_label: Any
    decision_threshold: float
    training_feature_quantiles: dict[str, dict[str, float]]
    classes: list[Any]
    display_name: str
    reported_metrics: dict[str, Any]
    reported_metrics_source: str | None
    feature_contract: str = CHERRY_FEATURE_CONTRACT
    classification_mode: str = "binary"
    class_names: list[str] | None = None

    @property
    def model(self) -> Any:
        return self.estimator

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        if self.classification_mode != "binary":
            raise ValueError("predict_proba solo admite modelos binarios; use predict_class_proba")
        probabilities = self.predict_class_proba(values)
        return probabilities[:, self.classes.index(self.positive_class_label)]

    def predict_class_proba(self, values: np.ndarray) -> np.ndarray:
        """Probabilidades por columna, en el orden explícito de ``classes``."""
        if self.model_type == "lightgbm":
            probabilities = np.asarray(self.estimator.predict(values), dtype="float64")
            if len(self.classes) == 2 and probabilities.ndim == 1:
                probabilities = np.column_stack((1.0 - probabilities, probabilities))
        else:
            probabilities = np.asarray(self.estimator.predict_proba(values), dtype="float64")
        if (probabilities.ndim != 2 or probabilities.shape != (len(values), len(self.classes))
            or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
            raise ValueError("El modelo portable devolvió probabilidades incompatibles con sus clases")
        return probabilities


class _PortableRandomForest:
    """Small JSON decision forest evaluator; no Python object deserialization."""

    def __init__(self, document: dict[str, Any], n_features: int) -> None:
        self.classes_ = np.asarray(document["classes"])
        self.n_features_in_ = n_features
        self.trees: list[dict[str, np.ndarray]] = []
        self.total_nodes = 0
        raw_trees = document.get("trees")
        if not isinstance(raw_trees, list) or not raw_trees or len(raw_trees) > 1_000:
            raise ValueError("El bundle no contiene un bosque aleatorio válido")
        for raw in raw_trees:
            if not isinstance(raw, dict):
                raise ValueError("Árbol inválido en el modelo portable")
            left = np.asarray(raw.get("children_left"), dtype="int64")
            right = np.asarray(raw.get("children_right"), dtype="int64")
            feature = np.asarray(raw.get("feature"), dtype="int64")
            threshold = np.asarray(raw.get("threshold"), dtype="float64")
            values = np.asarray(raw.get("values"), dtype="float64")
            count = left.size
            self.total_nodes += count
            if (
                count == 0 or count > 200_000 or self.total_nodes > 500_000 or right.size != count or feature.size != count
                or threshold.size != count or values.shape != (count, self.classes_.size)
                or not np.isfinite(threshold).all() or not np.isfinite(values).all() or np.any(values < 0)
            ):
                raise ValueError("La estructura de un árbol está incompleta o es inválida")
            internal = left >= 0
            internal_indexes = np.flatnonzero(internal)
            if np.any((right[internal] <= internal_indexes) | (left[internal] <= internal_indexes) | (left[internal] >= count) | (right[internal] >= count)):
                raise ValueError("Un árbol referencia nodos fuera de sus límites")
            depths = np.zeros(count, dtype="int32")
            for node in internal_indexes:
                depths[left[node]] = depths[node] + 1
                depths[right[node]] = depths[node] + 1
            if int(depths.max()) > 64:
                raise ValueError("Un árbol supera la profundidad máxima permitida")
            if np.any((feature[internal] < 0) | (feature[internal] >= n_features)):
                raise ValueError("Un árbol referencia features fuera del contrato")
            leaf = ~internal
            totals = values[leaf].sum(axis=1)
            if np.any(totals <= 0):
                raise ValueError("Un árbol contiene una hoja sin soporte de clases")
            values[leaf] = values[leaf] / totals[:, None]
            self.trees.append(
                {"left": left, "right": right, "feature": feature, "threshold": threshold, "values": values}
            )

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        matrix = np.asarray(values, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[1] != self.n_features_in_:
            raise ValueError("La cantidad de features no coincide con el modelo portable")
        result = np.zeros((matrix.shape[0], self.classes_.size), dtype="float64")
        for tree in self.trees:
            nodes = np.zeros(matrix.shape[0], dtype="int64")
            active = np.ones(matrix.shape[0], dtype=bool)
            while active.any():
                for node in np.unique(nodes[active]):
                    row_indexes = np.flatnonzero(active & (nodes == node))
                    left = tree["left"][node]
                    if left < 0:
                        result[row_indexes] += tree["values"][node]
                        active[row_indexes] = False
                        continue
                    feature_index = tree["feature"][node]
                    go_left = matrix[row_indexes, feature_index] <= tree["threshold"][node]
                    nodes[row_indexes[go_left]] = left
                    nodes[row_indexes[~go_left]] = tree["right"][node]
        return result / len(self.trees)


def _valid_manifest_and_members(archive: zipfile.ZipFile) -> tuple[dict[str, Any], zipfile.ZipInfo]:
    infos = archive.infolist()
    if len(infos) != 2:
        raise ValueError("El paquete portable debe contener solo el manifiesto y el modelo")
    by_name: dict[str, zipfile.ZipInfo] = {}
    total_size = 0
    for info in infos:
        name = info.filename
        mode = (info.external_attr >> 16) & 0o170000
        if (
            not name or name.startswith(("/", "\\")) or "/" in name or "\\" in name
            or name in {".", ".."} or info.is_dir() or mode == stat.S_IFLNK
        ):
            raise ValueError("El ZIP contiene rutas o miembros no permitidos")
        if name in by_name or info.flag_bits & 0x1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("El ZIP contiene nombres duplicados o miembros cifrados")
        if info.file_size > MAX_MODEL_MEMBER_BYTES:
            raise ValueError("Un archivo del modelo supera el tamaño descomprimido permitido")
        if info.file_size > max(info.compress_size, 1) * 100:
            raise ValueError("El ZIP tiene una relación de compresión no permitida")
        total_size += info.file_size
        by_name[name] = info
    if total_size > MAX_BUNDLE_BYTES or "manifest.json" not in by_name:
        raise ValueError("El ZIP supera el tamaño permitido o no incluye manifest.json")
    if set(by_name) - {"manifest.json", *[value[1] for value in _ALLOWED_MODEL_FORMATS.values()]}:
        raise ValueError("El ZIP contiene miembros que no pertenecen al formato portable")

    manifest_info = by_name["manifest.json"]
    if manifest_info.file_size > 1024 * 1024:
        raise ValueError("El manifiesto del modelo excede 1 MiB")
    manifest_bytes = archive.read(manifest_info)
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest.json no contiene JSON válido") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != PORTABLE_FORMAT or manifest.get("schema_version") != PORTABLE_SCHEMA_VERSION:
        raise ValueError("Formato o versión del manifiesto no soportados")
    display_name = manifest.get("name", "Modelo importado")
    if not isinstance(display_name, str) or not display_name.strip() or len(display_name) > 120:
        raise ValueError("El nombre visible del modelo debe tener entre 1 y 120 caracteres")

    model_format = manifest.get("model_format")
    resolved = _ALLOWED_MODEL_FORMATS.get(model_format)
    if resolved is None:
        raise ValueError("Formato de modelo portable no soportado")
    algorithm, expected_member = resolved
    if manifest.get("algorithm_id") != algorithm or manifest.get("model_member") != expected_member:
        raise ValueError("El algoritmo y el archivo del modelo no corresponden al formato declarado")
    contract = manifest.get("feature_contract")
    if not isinstance(contract, str) or contract not in FEATURE_CONTRACTS:
        raise ValueError("El manifiesto debe declarar un feature_contract soportado explícito")
    features = manifest.get("feature_names")
    normalized_features = [item.casefold() for item in features] if isinstance(features, list) and all(isinstance(item, str) for item in features) else []
    if (
        not isinstance(features, list) or len(features) != FEATURE_CONTRACTS[contract] or len(features) > MAX_FEATURES
        or any(not isinstance(item, str) or not item.strip() or len(item) > 160 for item in features)
        or len(set(features)) != len(features)
        or len(set(normalized_features)) != len(normalized_features)
    ):
        raise ValueError("feature_names debe coincidir con las bandas del contrato y contener nombres únicos incluso al ignorar mayúsculas")
    _validate_profile_feature_names(contract, features)
    if expected_member not in by_name:
        raise ValueError("El ZIP no contiene el archivo de modelo declarado")
    member = by_name[expected_member]
    expected_digest = manifest.get("model_sha256")
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ValueError("El manifiesto debe incluir SHA-256 del modelo")
    digest = hashlib.sha256()
    with archive.open(member, "r") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest.lower():
        raise ValueError("El checksum interno del modelo no coincide con el manifiesto")

    threshold = manifest.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("El threshold debe ser un número finito entre 0 y 1")
    positive = manifest.get("positive_class_label")
    classes = manifest.get("classes")
    def valid_label(value: Any) -> bool:
        return (
            isinstance(value, str)
            or (isinstance(value, int) and not isinstance(value, bool))
            or (isinstance(value, float) and math.isfinite(value))
        )

    mode = manifest.get("classification_mode", "binary")
    if mode == "binary":
        if (not valid_label(positive) or not isinstance(classes, list) or len(classes) != 2
            or any(not valid_label(label) for label in classes)
            or classes[0] == classes[1] or positive not in classes):
            raise ValueError("El manifiesto binario debe declarar explícitamente sus clases y clase positiva")
        class_names = manifest.get("class_names")
        if class_names is not None and (
            not isinstance(class_names, list) or len(class_names) != 2
            or any(not isinstance(name, str) or not name.strip() or len(name) > 160 for name in class_names)
            or len(set(class_names)) != len(class_names)
        ):
            raise ValueError("Los nombres de clase binarios deben ser dos etiquetas únicas")
    elif mode == "multiclass":
        class_names = manifest.get("class_names")
        if (not isinstance(classes, list) or not 2 <= len(classes) <= 256
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in classes)
            or any(a >= b for a, b in zip(classes, classes[1:]))
            or not isinstance(class_names, list) or len(class_names) != len(classes)
            or any(not isinstance(x, str) or not x.strip() or len(x) > 160 for x in class_names)
            or len(set(class_names)) != len(class_names)):
            raise ValueError("El manifiesto multiclase requiere classes numéricas ordenadas y class_names únicos alineados")
    else:
        raise ValueError("classification_mode no soportado")
    quantiles = manifest.get("training_feature_quantiles", {})
    if not isinstance(quantiles, dict) or len(quantiles) > MAX_FEATURES:
        raise ValueError("Las estadísticas de features del manifiesto no son válidas")
    for name, bounds in quantiles.items():
        if name not in features or not isinstance(bounds, dict):
            raise ValueError("El manifiesto contiene estadísticas para una feature desconocida")
        low, high = bounds.get("q01"), bounds.get("q99")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (low, high)) or low > high:
            raise ValueError("Los cuantiles de entrenamiento deben ser finitos y ordenados")
    reported_metrics = manifest.get("reported_metrics", {})
    if not isinstance(reported_metrics, dict) or len(reported_metrics) > 100:
        raise ValueError("El reporte aportado por el usuario debe ser un objeto JSON pequeño")
    _sanitize_report_value(reported_metrics)
    report_source = manifest.get("reported_metrics_source")
    if report_source is not None and (not isinstance(report_source, str) or len(report_source) > 160):
        raise ValueError("El origen del reporte aportado no es válido")
    return manifest, member


def _sanitize_report_value(value: Any, depth: int = 0) -> Any:
    if depth > 5:
        raise ValueError("El reporte aportado tiene demasiados niveles")
    if value is None or isinstance(value, (bool, str, int)):
        if isinstance(value, str) and len(value) > 1000:
            raise ValueError("Una etiqueta del reporte aportado es demasiado larga")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("El reporte aportado contiene valores no finitos")
        return value
    if isinstance(value, list):
        if len(value) > 500:
            raise ValueError("El reporte aportado contiene demasiados elementos")
        return [_sanitize_report_value(item, depth + 1) for item in value]
    if isinstance(value, dict):
        if len(value) > 100 or any(not isinstance(key, str) or len(key) > 100 for key in value):
            raise ValueError("El reporte aportado contiene claves inválidas")
        return {key: _sanitize_report_value(item, depth + 1) for key, item in value.items()}
    raise ValueError("El reporte aportado contiene un tipo JSON no permitido")


def load_portable_model(path: str | Path) -> PortableModel:
    """Validate and load a portable model package without Python pickle."""

    bundle_path = Path(path)
    if not bundle_path.is_file() or bundle_path.stat().st_size > MAX_BUNDLE_BYTES:
        raise ValueError("El paquete del modelo no existe o supera el tamaño permitido")
    try:
        archive = zipfile.ZipFile(bundle_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("El archivo no es un ZIP portable válido") from exc
    with archive:
        manifest, member = _valid_manifest_and_members(archive)
        algorithm = str(manifest["algorithm_id"])
        features = list(manifest["feature_names"])
        with tempfile.TemporaryDirectory(prefix="geocrop-model-") as temp_dir:
            model_path = Path(temp_dir) / member.filename
            with archive.open(member, "r") as source, model_path.open("wb") as target:
                total = 0
                while chunk := source.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_MODEL_MEMBER_BYTES:
                        raise ValueError("El archivo del modelo superó el límite durante la lectura")
                    target.write(chunk)

            model_format = manifest["model_format"]
            if model_format == "random_forest_json":
                if model_path.stat().st_size > MAX_RF_JSON_BYTES:
                    raise ValueError("El JSON del bosque aleatorio supera el límite permitido")
                document = json.loads(model_path.read_text(encoding="utf-8"))
                if not isinstance(document, dict) or document.get("format") != "geocropai-random-forest-v1":
                    raise ValueError("El contenido JSON no corresponde al formato de bosque portable")
                if document.get("classes") != manifest["classes"]:
                    raise ValueError("Las clases del bosque no coinciden con el manifiesto o faltan")
                estimator = _PortableRandomForest(document, len(features))
            elif algorithm == "xgboost":
                from xgboost import XGBClassifier

                estimator = XGBClassifier()
                estimator.load_model(str(model_path))
            elif algorithm == "catboost":
                from catboost import CatBoostClassifier

                estimator = CatBoostClassifier()
                estimator.load_model(str(model_path), format="cbm")
            else:
                import lightgbm as lgb

                estimator = lgb.Booster(model_file=str(model_path))

        # CatBoost currently restores ``n_features_in_`` as 0 from CBM files,
        # even when ``feature_names_`` and prediction both retain the full
        # trained input contract. Prefer its persisted feature-name list.
        if algorithm == "catboost" and getattr(estimator, "feature_names_", None):
            n_features = len(estimator.feature_names_)
        else:
            n_features = estimator.get_feature_count() if hasattr(estimator, "get_feature_count") else getattr(estimator, "n_features_in_", None)
        if n_features is None and hasattr(estimator, "num_feature"):
            n_features = estimator.num_feature()
        if n_features is not None and int(n_features) != len(features):
            raise ValueError(f"El número de features del modelo ({n_features}) no coincide con manifest.json ({len(features)})")
        classes = list(manifest["classes"])
        model_classes = list(getattr(estimator, "classes_", classes))
        if hasattr(estimator, "classes_") and not np.array_equal(np.asarray(model_classes), np.asarray(classes)):
            raise ValueError("Las etiquetas de clase del manifiesto no coinciden con el modelo")
        if algorithm == "lightgbm":
            native_count = int(estimator.num_model_per_iteration())
            expected_count = len(classes) if manifest.get("classification_mode", "binary") == "multiclass" and len(classes) > 2 else 1
            if native_count != expected_count:
                raise ValueError("La cantidad de clases del manifiesto no coincide con el modelo LightGBM")
        model = PortableModel(
            model_type=algorithm,
            estimator=estimator,
            feature_names=features,
            positive_class_label=manifest.get("positive_class_label"),
            decision_threshold=float(manifest["threshold"]),
            training_feature_quantiles=manifest.get("training_feature_quantiles", {}),
            classes=classes,
            display_name=manifest.get("name", "Modelo importado"),
            reported_metrics=_sanitize_report_value(manifest.get("reported_metrics", {})),
            reported_metrics_source=manifest.get("reported_metrics_source"),
            feature_contract=manifest["feature_contract"],
            classification_mode=manifest.get("classification_mode", "binary"),
            class_names=manifest.get("class_names"),
        )
        probe = np.zeros((1, len(features)), dtype="float32")
        probability = model.predict_class_proba(probe)
        if probability.shape != (1, len(classes)):
            raise ValueError("El modelo no generó una probabilidad válida en la comprobación inicial")
        return model
