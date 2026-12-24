"""Explicit feature contracts shared by cherry model training and inference."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
import re
from typing import Any

import numpy as np

CHERRY_S2_50 = "cerezo_sentinel2_50_v1"
CHERRY_S2_S1_60 = "cerezo_sentinel2_sentinel1_60_v1"
CHERRY_S2_50_TESSERA_128 = "cerezo_sentinel2_50_tessera_128_v1"
CHERRY_S2_S1_60_TESSERA_128 = "cerezo_sentinel2_sentinel1_60_tessera_128_v1"
WORLDVIEW3_VNIR_MULTI8 = "worldview3_vnir_multi8_v1"
WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES = (
    "WV3_Coastal",
    "WV3_Blue",
    "WV3_Green",
    "WV3_Yellow",
    "WV3_Red",
    "WV3_RedEdge",
    "WV3_NIR1",
    "WV3_NIR2",
)

TESSERA_DIMENSIONS = 128
TESSERA_FEATURE_NAMES = tuple(f"tessera_{index:03d}" for index in range(TESSERA_DIMENSIONS))
TESSERA_METADATA_COLUMNS = frozenset({
    "tessera_year",
    "tessera_dataset",
    "tessera_dataset_version",
    "tessera_dataset_variant",
    "tessera_geotessera_version",
    "tessera_resolution_meters",
})
DEFAULT_METADATA_COLUMNS = frozenset({
    ".geo",
    "system:index",
    "especie_original",
    "polygon_id",
    "spatial_group",
    "source_polygon_id",
    "sample_id",
    "longitude",
    "latitude",
})

BASE_FEATURE_COUNTS = {
    CHERRY_S2_50: 50,
    CHERRY_S2_S1_60: 60,
}
COMBINED_FEATURE_CONTRACTS = {
    CHERRY_S2_50_TESSERA_128: (CHERRY_S2_50, 50),
    CHERRY_S2_S1_60_TESSERA_128: (CHERRY_S2_S1_60, 60),
}
FEATURE_CONTRACT_COUNTS = {
    **BASE_FEATURE_COUNTS,
    **{
        contract: base_count + TESSERA_DIMENSIONS
        for contract, (_base_contract, base_count) in COMBINED_FEATURE_CONTRACTS.items()
    },
    WORLDVIEW3_VNIR_MULTI8: len(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES),
}
TESSERA_DATASET_MANIFEST_FORMAT = "geocropai-cherry-tessera-dataset"
_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def resolve_feature_names(
    columns: Iterable[Any],
    *,
    feature_contract: str | None,
    target_column: str,
    metadata_columns: Iterable[str] = (),
) -> list[str] | None:
    """Resolve one exact, ordered predictor list or preserve legacy selection.

    For older arbitrary CSVs with no declared profile, ``None`` preserves the
    historical numeric-column behavior. A CSV that contains TESSERA dimensions
    must always choose an explicit profile so those values cannot slip into a
    Sentinel-only model by automatic numeric-column discovery.
    """
    if hasattr(columns, "columns"):
        columns = columns.columns
    names = [str(column) for column in columns]
    normalized_metadata = (
        {str(column) for column in metadata_columns}
        | set(DEFAULT_METADATA_COLUMNS)
        | set(TESSERA_METADATA_COLUMNS)
    )
    if target_column not in names:
        raise ValueError(f"El dataset no contiene la columna target '{target_column}'.")

    predictor_names = [
        name for name in names
        if name != target_column and name not in normalized_metadata
    ]
    tessera_dimensions = [name for name in predictor_names if name.startswith("tessera_")]

    if feature_contract is None:
        if tessera_dimensions:
            raise ValueError(
                "El CSV contiene columnas TESSERA; selecciona explícitamente Sentinel solo "
                "o Sentinel + TESSERA antes de entrenar."
            )
        return None

    if feature_contract == WORLDVIEW3_VNIR_MULTI8:
        if tuple(predictor_names) != WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES:
            raise ValueError(
                "El perfil WV-3 VNIR Multi-8 requiere exactamente las ocho bandas canónicas "
                "en orden, sin columnas predictoras adicionales."
            )
        return list(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES)

    if feature_contract in BASE_FEATURE_COUNTS:
        base_count = BASE_FEATURE_COUNTS[feature_contract]
        base_names = [name for name in predictor_names if not name.startswith("tessera_")]
        if len(base_names) != base_count:
            raise ValueError(
                f"El contrato {feature_contract} requiere exactamente {base_count} features Sentinel; "
                f"se encontraron {len(base_names)}."
            )
        return base_names

    combined = COMBINED_FEATURE_CONTRACTS.get(feature_contract)
    if combined is None:
        if tessera_dimensions:
            raise ValueError(f"Contrato de features no soportado para columnas TESSERA: {feature_contract!r}.")
        return None

    _base_contract, base_count = combined
    present_tessera = set(tessera_dimensions)
    expected_tessera = set(TESSERA_FEATURE_NAMES)
    if present_tessera != expected_tessera or len(tessera_dimensions) != TESSERA_DIMENSIONS:
        raise ValueError(
            "El contrato Sentinel + TESSERA requiere exactamente las 128 dimensiones "
            "tessera_000 a tessera_127, sin duplicados."
        )
    base_names = [name for name in predictor_names if not name.startswith("tessera_")]
    if len(base_names) != base_count:
        raise ValueError(
            f"El contrato combinado requiere {base_count} features Sentinel; "
            f"se encontraron {len(base_names)}."
        )
    expected_total = base_count + TESSERA_DIMENSIONS
    if len(predictor_names) != expected_total:
        raise ValueError(
            f"El contrato combinado admite {expected_total} variables predictoras exactas; "
            f"se encontraron {len(predictor_names)}. Revisa columnas auxiliares o duplicadas."
        )
    return [*base_names, *TESSERA_FEATURE_NAMES]


def combined_contract_for_base(feature_contract: str) -> str:
    """Return the combined version of a supported Sentinel base contract."""
    for combined_contract, (base_contract, _count) in COMBINED_FEATURE_CONTRACTS.items():
        if feature_contract == base_contract:
            return combined_contract
    raise ValueError(f"No existe contrato TESSERA para el perfil Sentinel {feature_contract!r}.")


def validate_tessera_dataset_manifest(
    manifest: Any,
    *,
    csv_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate the provenance manifest paired with an enriched cherry CSV."""
    if not isinstance(manifest, dict):
        raise ValueError("El dataset combinado requiere un manifiesto TESSERA completo.")
    if manifest.get("format") != TESSERA_DATASET_MANIFEST_FORMAT or manifest.get("schema_version") != 1:
        raise ValueError("Formato o versión de manifiesto TESSERA no soportados.")
    contract = manifest.get("feature_contract")
    combined = COMBINED_FEATURE_CONTRACTS.get(contract)
    if combined is None:
        raise ValueError("El manifiesto debe declarar un contrato Sentinel + TESSERA soportado.")
    base_contract, base_count = combined
    if manifest.get("base_feature_contract") != base_contract:
        raise ValueError("El contrato Sentinel base no coincide con el contrato combinado.")

    feature_names = manifest.get("feature_names")
    if not isinstance(feature_names, list) or len(feature_names) != base_count + TESSERA_DIMENSIONS:
        raise ValueError("El manifiesto debe declarar todas las features del contrato combinado.")
    if any(not isinstance(name, str) or not name.strip() for name in feature_names):
        raise ValueError("El manifiesto contiene nombres de feature vacíos o inválidos.")
    if len(set(feature_names)) != len(feature_names) or tuple(feature_names[-TESSERA_DIMENSIONS:]) != TESSERA_FEATURE_NAMES:
        raise ValueError("El manifiesto debe terminar con tessera_000 a tessera_127 en orden y sin duplicados.")
    if any(name.startswith("tessera_") for name in feature_names[:base_count]):
        raise ValueError("Las features Sentinel del manifiesto no pueden incluir dimensiones TESSERA.")

    for field in ("source_csv_sha256", "embedding_csv_sha256", "combined_csv_sha256"):
        if not isinstance(manifest.get(field), str) or not _SHA256_RE.fullmatch(manifest[field]):
            raise ValueError(f"El manifiesto requiere un SHA-256 válido en '{field}'.")
    if csv_sha256 is not None and manifest["combined_csv_sha256"].lower() != csv_sha256.lower():
        raise ValueError("El checksum del CSV no coincide con el manifiesto TESSERA.")

    for field in ("sample_count", "source_sample_count", "complete_parcel_count", "excluded_incomplete_parcel_count", "points_per_parcel"):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"El manifiesto requiere un entero no negativo en '{field}'.")
    if manifest["sample_count"] < 1 or manifest["complete_parcel_count"] < 1 or manifest["points_per_parcel"] < 1:
        raise ValueError("El manifiesto debe describir una cohorte no vacía y parcelas con puntos.")
    if manifest["sample_count"] != manifest["complete_parcel_count"] * manifest["points_per_parcel"]:
        raise ValueError("La cohorte combinada debe conservar todas las muestras de cada parcela completa.")
    if manifest.get("cohort_policy") != "retain_complete_parcels_only":
        raise ValueError("La política nodata debe excluir parcelas incompletas de la cohorte combinada.")

    embedding = manifest.get("embedding_manifest")
    if not isinstance(embedding, dict):
        raise ValueError("El manifiesto no incluye la procedencia del producto TESSERA.")
    required_text = (
        "dataset_name", "dataset_version", "dataset_variant", "geotessera_version",
        "temporal_aggregation", "value_dtype", "value_representation", "nodata_policy",
        "window_start", "window_end", "coordinate_crs",
    )
    if any(not isinstance(embedding.get(field), str) or not embedding[field].strip() for field in required_text):
        raise ValueError("La procedencia TESSERA contiene campos textuales requeridos vacíos.")
    if (embedding["dataset_name"] != "1.1-dclimate" or embedding["dataset_version"] != "1.1"
            or embedding["dataset_variant"] != "dclimate" or embedding["temporal_aggregation"] != "annual"
            or embedding["value_dtype"] != "float32" or embedding["value_representation"] != "dequantized"
            or embedding["nodata_policy"] != "exclude_nonfinite_samples"
            or embedding.get("dimension_count") != TESSERA_DIMENSIONS or embedding.get("resolution_meters") != 10):
        raise ValueError("La procedencia TESSERA no coincide con el contrato anual 1.1-dclimate de 128 dimensiones a 10 m.")
    year = embedding.get("embedding_year")
    if isinstance(year, bool) or not isinstance(year, int) or not 2017 <= year <= 2025:
        raise ValueError("El manifiesto requiere un año TESSERA soportado.")
    try:
        start = date.fromisoformat(embedding["window_start"])
        end = date.fromisoformat(embedding["window_end"])
    except ValueError as exc:
        raise ValueError("La ventana TESSERA debe usar fechas ISO YYYY-MM-DD.") from exc
    if start != date(year, 1, 1) or end != date(year, 12, 31):
        raise ValueError("La ventana TESSERA debe abarcar el año calendario completo del embedding.")

    validated = dict(manifest)
    validated["embedding_manifest"] = dict(embedding)
    return validated


def resolve_training_feature_contract(
    *,
    feature_mode: str,
    base_feature_contract: str | None,
    dataset_schema: Any,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve an explicit UI mode against a dataset's verified sidecar."""
    if feature_mode not in {"sentinel_only", "sentinel_plus_tessera"}:
        raise ValueError(f"Modo de variables no soportado: {feature_mode!r}.")
    schema = dataset_schema if isinstance(dataset_schema, dict) else {}
    stored_contract = schema.get("base_feature_contract") or schema.get("feature_contract")
    stored_manifest = schema.get("tessera_manifest")
    manifest = validate_tessera_dataset_manifest(stored_manifest) if stored_manifest is not None else None

    inferred_base = base_feature_contract or stored_contract
    if inferred_base in COMBINED_FEATURE_CONTRACTS:
        inferred_base = COMBINED_FEATURE_CONTRACTS[inferred_base][0]
    if inferred_base is None and manifest is not None:
        inferred_base = manifest["base_feature_contract"]
    if inferred_base is not None and inferred_base not in BASE_FEATURE_COUNTS:
        raise ValueError(f"Contrato Sentinel base no soportado: {inferred_base!r}.")

    if feature_mode == "sentinel_plus_tessera":
        if manifest is None:
            raise ValueError("El modo Sentinel + TESSERA requiere un dataset con manifiesto verificado.")
        if inferred_base is None:
            inferred_base = manifest["base_feature_contract"]
        expected = combined_contract_for_base(inferred_base)
        if manifest["feature_contract"] != expected:
            raise ValueError("El perfil Sentinel seleccionado no coincide con el dataset TESSERA enriquecido.")
        return expected, manifest
    return inferred_base, manifest


def resolve_dataset_training_feature_mode(
    dataset_schema: Any,
    *,
    requested_feature_mode: str = "sentinel_only",
) -> str:
    """Use a validated dataset manifest to select the training mode automatically."""
    if requested_feature_mode not in {"sentinel_only", "sentinel_plus_tessera"}:
        raise ValueError(f"Modo de variables no soportado: {requested_feature_mode!r}.")
    schema = dataset_schema if isinstance(dataset_schema, dict) else {}
    manifest = schema.get("tessera_manifest")
    if manifest is None:
        if requested_feature_mode == "sentinel_plus_tessera":
            raise ValueError("El modo Sentinel + TESSERA requiere un dataset con manifiesto verificado.")
        return "sentinel_only"
    validate_tessera_dataset_manifest(manifest)
    return "sentinel_plus_tessera"


def validate_tessera_inference_sidecar(
    sidecar: Any,
    *,
    training_manifest: Any,
    raster_info: dict[str, Any],
    raster_sha256: str,
) -> dict[str, Any]:
    """Fail closed unless an inference raster matches its model's TESSERA contract."""
    trained = validate_tessera_dataset_manifest(training_manifest)
    if not isinstance(sidecar, dict):
        raise ValueError("El GeoTIFF combinado requiere un sidecar TESSERA válido")
    if sidecar.get("format") != "geocropai-cherry-tessera-inference-stack" or sidecar.get("schema_version") != 1:
        raise ValueError("Formato o versión del sidecar de inferencia TESSERA no soportados")
    if sidecar.get("feature_contract") != trained["feature_contract"] or sidecar.get("base_feature_contract") != trained["base_feature_contract"]:
        raise ValueError("El contrato del raster TESSERA no coincide con el modelo")
    if sidecar.get("feature_names") != trained["feature_names"]:
        raise ValueError("El orden de bandas del raster no coincide con el modelo entrenado")
    if sidecar.get("resampling") != "nearest":
        raise ValueError("El stack TESSERA debe usar remuestreo nearest-neighbour")
    if not isinstance(raster_sha256, str) or sidecar.get("raster_sha256") != raster_sha256:
        raise ValueError("El checksum del GeoTIFF no coincide con el sidecar TESSERA")
    source_hashes = sidecar.get("source_sha256")
    required_source_keys = (
        "sentinel_raster",
        "tessera_raster",
        "training_manifest",
        "raster_metadata_manifest",
    )
    if not isinstance(source_hashes, dict) or any(
        not isinstance(source_hashes.get(key), str)
        or not _SHA256_RE.fullmatch(source_hashes[key])
        for key in required_source_keys
    ):
        raise ValueError("El sidecar requiere SHA-256 válidos para rasters y manifiestos de origen")

    identity = sidecar.get("embedding_identity")
    if not isinstance(identity, dict):
        raise ValueError("El sidecar no declara la identidad del embedding TESSERA")
    trained_identity = trained["embedding_manifest"]
    identity_fields = (
        "dataset_name", "dataset_version", "dataset_variant", "geotessera_version",
        "embedding_year", "temporal_aggregation", "dimension_count", "resolution_meters",
        "value_dtype", "value_representation", "window_start", "window_end", "coordinate_crs",
    )
    if any(identity.get(field) != trained_identity.get(field) for field in identity_fields):
        raise ValueError("La identidad o el año de TESSERA no coincide con el entrenamiento")

    grid = sidecar.get("grid")
    if not isinstance(grid, dict):
        raise ValueError("El sidecar no declara la grilla del GeoTIFF")
    if grid.get("crs") != raster_info.get("crs"):
        raise ValueError("El CRS declarado por el sidecar no coincide con el GeoTIFF")
    for field in ("width", "height"):
        value = grid.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != raster_info.get(field):
            raise ValueError(f"La dimensión {field} declarada por el sidecar no coincide con el GeoTIFF")
    transform = grid.get("transform")
    observed_transform = raster_info.get("transform")
    if (
        not isinstance(transform, list) or len(transform) != 6
        or not isinstance(observed_transform, (list, tuple)) or len(observed_transform) != 6
    ):
        raise ValueError("La transformación del sidecar debe contener seis coeficientes affine")
    try:
        transform_values = np.asarray(transform, dtype="float64")
        observed_values = np.asarray(observed_transform, dtype="float64")
    except (TypeError, ValueError) as exc:
        raise ValueError("La transformación del sidecar contiene coeficientes no numéricos") from exc
    if not np.isfinite(transform_values).all() or not np.isfinite(observed_values).all():
        raise ValueError("La transformación del sidecar contiene coeficientes no finitos")
    if not np.allclose(transform_values, observed_values, rtol=0, atol=1e-9):
        raise ValueError("La transformación declarada por el sidecar no coincide con el GeoTIFF")
    if raster_info.get("count") != len(trained["feature_names"]):
        raise ValueError("La cantidad de bandas del GeoTIFF no coincide con el contrato entrenado")
    return dict(sidecar)
