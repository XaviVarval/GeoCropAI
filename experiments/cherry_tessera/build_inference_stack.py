"""Build a bounded-window Sentinel + TESSERA raster stack for experiments.

The trusted raster metadata manifest accepts GeoTessera's native
``tessera_metadata.json`` fields (``dataset_version``,
``dataset_version_path``, ``dataset_variant``, ``format``, ``year`` and
``source``). If it also declares ``feature_names``, they must be the exact
128-dimensional order; an optional ``source_tags`` map pins additional TIFF
tags. The raster's dataset tags are checked against the native sidecar and the
exporter tags ``TESSERA_YEAR``, ``TESSERA_SOURCE``, ``TESSERA_MODEL``,
``TESSERA_BUILD_VERSION`` and ``TESSERA_BANDS`` are validated. The metadata
manifest is an explicit trust input; the function checks its declarations
against the raster.

This utility creates an experimental raster product. It does not promote it to
the operational inference flow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from experiments.cherry_tessera.contract import TESSERA_FEATURE_NAMES
from src.models.feature_contracts import validate_tessera_dataset_manifest


INFERENCE_STACK_FORMAT = "geocropai-cherry-tessera-inference-stack"
REQUIRED_EXPORT_TAGS = frozenset(
    {"TESSERA_YEAR", "TESSERA_SOURCE", "TESSERA_MODEL", "TESSERA_BUILD_VERSION", "TESSERA_BANDS"}
)
REQUIRED_DATASET_TAGS = frozenset(
    {"TESSERA_DATASET_VERSION", "TESSERA_DATASET_VERSION_PATH", "TESSERA_DATASET_VARIANT"}
)
EMBEDDING_IDENTITY_KEYS = (
    "dataset_name",
    "dataset_version",
    "dataset_variant",
    "geotessera_version",
    "embedding_year",
    "temporal_aggregation",
    "dimension_count",
    "resolution_meters",
    "value_dtype",
    "value_representation",
    "window_start",
    "window_end",
    "coordinate_crs",
)
_SEASON_YEAR = re.compile(r"^(?P<stem>.+)_(?P<season>inv|ver|prim|oto)(?P<year>\d{2}|\d{4})$", re.IGNORECASE)
_MAX_WINDOW_SIZE = 512


def _read_manifest(value: str | Path | Mapping[str, Any], label: str) -> tuple[dict[str, Any], str]:
    """Read a JSON manifest or accept an in-memory mapping and hash its bytes."""
    if isinstance(value, Mapping):
        manifest = dict(value)
        raw = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    else:
        path = Path(value)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise FileNotFoundError(f"No se pudo leer {label}: {path}") from exc
        try:
            manifest = json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{label} debe ser un manifiesto JSON válido") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{label} debe contener un objeto JSON")
    return manifest, hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_feature_name(name: str) -> str:
    """Canonicalize only the year in a recognized seasonal suffix."""
    match = _SEASON_YEAR.fullmatch(name)
    if match is None:
        return name
    return f"{match.group('stem')}_{match.group('season').lower()}"


def _validate_sentinel_descriptions(descriptions: tuple[str | None, ...], base_features: list[str]) -> None:
    if len(descriptions) != len(base_features) or any(not isinstance(item, str) or not item.strip() for item in descriptions):
        raise ValueError("El raster Sentinel requiere una descripción no vacía para cada feature base")
    actual = [item.strip() for item in descriptions if item is not None]
    expected = [item.strip() for item in base_features]
    actual_keys = [_canonical_feature_name(name) for name in actual]
    expected_keys = [_canonical_feature_name(name) for name in expected]
    if len(set(actual_keys)) != len(actual_keys) or len(set(expected_keys)) != len(expected_keys):
        raise ValueError("La canonicalización estacional produjo nombres de feature duplicados")
    if actual_keys != expected_keys:
        raise ValueError("Las descripciones u orden de bandas Sentinel no coinciden con las features base del manifiesto")


def _parse_band_order(value: Any) -> list[int]:
    if isinstance(value, list):
        raw = value
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            decoded = [part.strip() for part in value.split(",")]
        raw = decoded
    else:
        raise ValueError("TESSERA_BANDS debe declarar el orden de bandas como lista o texto JSON")
    if not isinstance(raw, list) or len(raw) != len(TESSERA_FEATURE_NAMES):
        raise ValueError("TESSERA_BANDS debe contener las 128 bandas en orden")
    result: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError("TESSERA_BANDS contiene un índice no válido")
        try:
            index = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError("TESSERA_BANDS contiene un índice no entero") from exc
        if isinstance(item, float) and item != index:
            raise ValueError("TESSERA_BANDS contiene un índice no entero")
        result.append(index)
    if result != list(range(len(TESSERA_FEATURE_NAMES))):
        raise ValueError("TESSERA_BANDS no está en el orden canónico 0 a 127")
    return result


def _validate_raster_metadata(
    manifest: dict[str, Any],
    training_manifest: dict[str, Any],
    raster_tags: Mapping[str, Any],
    tessera_descriptions: tuple[str | None, ...],
    tessera_count: int,
) -> dict[str, Any]:
    embedding = training_manifest["embedding_manifest"]
    if manifest.get("format") != "tiff":
        raise ValueError("El manifiesto TESSERA debe identificar un export GeoTIFF")
    dataset_version = manifest.get("dataset_version")
    dataset_variant = manifest.get("dataset_variant")
    version_path = manifest.get("dataset_version_path")
    year = manifest.get("year")
    source = manifest.get("source")
    if not all(isinstance(value, str) and value.strip() for value in (dataset_version, dataset_variant, version_path, source)):
        raise ValueError("El manifiesto raster debe declarar version, version_path, variant y source")
    if isinstance(year, bool) or not isinstance(year, int):
        raise ValueError("El manifiesto raster debe declarar el año TESSERA como entero")
    expected_identity = {
        "dataset_version": embedding["dataset_version"],
        "dataset_variant": embedding["dataset_variant"],
        "year": embedding["embedding_year"],
    }
    for field, expected in expected_identity.items():
        actual = year if field == "year" else manifest.get(field)
        if actual != expected:
            raise ValueError(f"La identidad TESSERA '{field}' del raster no coincide con el manifiesto de entrenamiento")
    expected_dataset_name = f"{dataset_version}-{dataset_variant}"
    if manifest.get("dataset_name", expected_dataset_name) != embedding["dataset_name"]:
        raise ValueError("El producto TESSERA del raster no coincide con el manifiesto de entrenamiento")
    if "geotessera_version" in manifest and manifest["geotessera_version"] != embedding["geotessera_version"]:
        raise ValueError("La versión GeoTessera del raster no coincide con el manifiesto de entrenamiento")
    for field in EMBEDDING_IDENTITY_KEYS:
        if field in manifest and manifest[field] != embedding.get(field):
            raise ValueError(f"La identidad TESSERA '{field}' del raster no coincide con el manifiesto de entrenamiento")

    names = manifest.get("feature_names")
    if names is not None and names != list(TESSERA_FEATURE_NAMES):
        raise ValueError("El manifiesto raster debe declarar tessera_000 a tessera_127 en orden exacto")
    if tessera_count != len(TESSERA_FEATURE_NAMES):
        raise ValueError("El raster TESSERA debe contener exactamente 128 bandas")

    missing = (REQUIRED_DATASET_TAGS | REQUIRED_EXPORT_TAGS).difference(raster_tags)
    if missing:
        raise ValueError(f"El raster omite tags requeridos por GeoTessera: {sorted(missing)}")
    expected_tags = {
        "TESSERA_DATASET_VERSION": dataset_version,
        "TESSERA_DATASET_VERSION_PATH": version_path,
        "TESSERA_DATASET_VARIANT": dataset_variant,
        "TESSERA_YEAR": str(year),
        "TESSERA_SOURCE": source,
    }
    for key, expected_value in expected_tags.items():
        if str(raster_tags[key]) != str(expected_value):
            raise ValueError(f"El tag raster {key!r} no coincide con tessera_metadata.json")
    for key in ("TESSERA_MODEL", "TESSERA_BUILD_VERSION"):
        if not str(raster_tags[key]).strip():
            raise ValueError(f"El tag raster requerido {key!r} está vacío")

    trusted_source_tags = manifest.get("source_tags")
    if trusted_source_tags is not None:
        if not isinstance(trusted_source_tags, dict):
            raise ValueError("source_tags debe ser un mapa de tags GeoTIFF esperados")
        for key, expected_value in trusted_source_tags.items():
            if key not in raster_tags or str(raster_tags[key]) != str(expected_value):
                raise ValueError(f"El tag raster {key!r} no coincide con el manifiesto TESSERA confiable")
    band_order = _parse_band_order(raster_tags["TESSERA_BANDS"])

    expected_descriptions = [f"Tessera_Band_{index}" for index in range(len(TESSERA_FEATURE_NAMES))]
    normalized_descriptions = [item.strip() if isinstance(item, str) else "" for item in tessera_descriptions]
    has_named_features = names == list(TESSERA_FEATURE_NAMES)
    if any(normalized_descriptions) and normalized_descriptions not in (
        expected_descriptions,
        list(TESSERA_FEATURE_NAMES),
    ):
        raise ValueError("Las descripciones del raster TESSERA no confirman el orden declarado 0 a 127")
    if not any(normalized_descriptions) and not has_named_features:
        raise ValueError("Sin descripciones de banda, el manifiesto debe enumerar tessera_000 a tessera_127")
    if band_order != list(range(len(TESSERA_FEATURE_NAMES))):
        raise ValueError("TESSERA_BANDS no corresponde al orden de las 128 features declaradas")
    return {
        "dataset_name": embedding["dataset_name"],
        "dataset_version": dataset_version,
        "dataset_variant": dataset_variant,
        "embedding_year": year,
        "geotessera_version": embedding["geotessera_version"],
    }


def _write_windows(
    sentinel: rasterio.io.DatasetReader,
    tessera: rasterio.io.DatasetReader,
    temporary_output: Path,
    *,
    base_features: list[str],
    base_count: int,
    window_size: int,
) -> None:
    profile = sentinel.profile.copy()
    profile.update(
        driver="GTiff",
        count=base_count + len(TESSERA_FEATURE_NAMES),
        dtype="float32",
        width=sentinel.width,
        height=sentinel.height,
        crs=sentinel.crs,
        transform=sentinel.transform,
        compress="deflate",
        predictor=3,
    )
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.pop("tiled", None)
    with WarpedVRT(
        tessera,
        crs=sentinel.crs,
        transform=sentinel.transform,
        width=sentinel.width,
        height=sentinel.height,
        resampling=Resampling.nearest,
        dtype="float32",
    ) as aligned_tessera, rasterio.open(temporary_output, "w", **profile) as destination:
        for row_off in range(0, sentinel.height, window_size):
            for col_off in range(0, sentinel.width, window_size):
                window = Window(
                    col_off=col_off,
                    row_off=row_off,
                    width=min(window_size, sentinel.width - col_off),
                    height=min(window_size, sentinel.height - row_off),
                )
                base_data = sentinel.read(window=window, out_dtype="float32")
                tessera_data = aligned_tessera.read(window=window, out_dtype="float32")
                destination.write(base_data, indexes=tuple(range(1, base_count + 1)), window=window)
                destination.write(
                    tessera_data,
                    indexes=tuple(range(base_count + 1, base_count + len(TESSERA_FEATURE_NAMES) + 1)),
                    window=window,
                )
        for index, name in enumerate([*base_features, *TESSERA_FEATURE_NAMES], start=1):
            destination.set_band_description(index, name)


def build_inference_stack(
    *,
    sentinel_raster: str | Path,
    tessera_raster: str | Path,
    training_manifest: str | Path | Mapping[str, Any],
    raster_metadata_manifest: str | Path | Mapping[str, Any],
    output_raster: str | Path,
    window_size: int = 256,
) -> dict[str, Any]:
    """Build the exact ordered float32 inference stack without full raster reads.

    The output GeoTIFF and adjacent ``<output>.tessera.json`` are both
    write-once. Data is processed in bounded windows and TESSERA is resampled
    onto the exact Sentinel grid with nearest-neighbour resampling.
    """
    sentinel_path = Path(sentinel_raster)
    tessera_path = Path(tessera_raster)
    output_path = Path(output_raster)
    sidecar_path = Path(f"{output_path}.tessera.json")
    if output_path.exists() or sidecar_path.exists():
        raise FileExistsError("El raster de salida o su sidecar ya existe; no se sobrescribirá")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or not 1 <= window_size <= _MAX_WINDOW_SIZE:
        raise ValueError(f"window_size debe ser un entero entre 1 y {_MAX_WINDOW_SIZE}")
    if not sentinel_path.is_file() or not tessera_path.is_file():
        raise FileNotFoundError("Se requieren los rasters Sentinel y TESSERA")

    training, training_manifest_hash = _read_manifest(training_manifest, "manifiesto de entrenamiento")
    metadata, raster_manifest_hash = _read_manifest(raster_metadata_manifest, "manifiesto raster confiable")
    validated_training = validate_tessera_dataset_manifest(training)
    base_count = len(validated_training["feature_names"]) - len(TESSERA_FEATURE_NAMES)
    base_features = validated_training["feature_names"][:base_count]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve no destination paths until all contracts and source metadata pass.
    with rasterio.open(sentinel_path) as sentinel, rasterio.open(tessera_path) as tessera:
        if sentinel.crs is None or tessera.crs is None:
            raise ValueError("Ambos rasters requieren CRS válido para alinear la grilla")
        if sentinel.width < 1 or sentinel.height < 1 or sentinel.transform is None:
            raise ValueError("El raster Sentinel no declara una grilla válida")
        if sentinel.count != base_count:
            raise ValueError("El conteo de bandas Sentinel no coincide con las features base del manifiesto")
        _validate_sentinel_descriptions(sentinel.descriptions, base_features)
        embedding_identity = _validate_raster_metadata(
            metadata,
            validated_training,
            tessera.tags(),
            tessera.descriptions,
            tessera.count,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        raster_fd, raster_temp_name = tempfile.mkstemp(
            prefix=f".{output_path.name}.", suffix=".tmp.tif", dir=output_path.parent
        )
        os.close(raster_fd)
        os.unlink(raster_temp_name)
        temporary_raster = Path(raster_temp_name)
        sidecar_fd, sidecar_temp_name = tempfile.mkstemp(
            prefix=f".{sidecar_path.name}.", suffix=".tmp", dir=output_path.parent
        )
        os.close(sidecar_fd)
        temporary_sidecar = Path(sidecar_temp_name)
        published_raster = False
        published_sidecar = False
        try:
            _write_windows(
                sentinel,
                tessera,
                temporary_raster,
                base_features=base_features,
                base_count=base_count,
                window_size=window_size,
            )
            source_hashes = {
                "sentinel_raster": _sha256_file(sentinel_path),
                "tessera_raster": _sha256_file(tessera_path),
                "training_manifest": training_manifest_hash,
                "raster_metadata_manifest": raster_manifest_hash,
            }
            output_hash = _sha256_file(temporary_raster)
            sidecar = {
                "format": INFERENCE_STACK_FORMAT,
                "schema_version": 1,
                "feature_contract": validated_training["feature_contract"],
                "base_feature_contract": validated_training["base_feature_contract"],
                "feature_names": validated_training["feature_names"],
                "raster_sha256": output_hash,
                "source_sha256": source_hashes,
                "grid": {
                    "crs": sentinel.crs.to_string(),
                    "width": sentinel.width,
                    "height": sentinel.height,
                    "transform": list(sentinel.transform)[:6],
                },
                "resampling": "nearest",
                "embedding_identity": {
                    key: validated_training["embedding_manifest"][key]
                    for key in EMBEDDING_IDENTITY_KEYS
                },
                "embedding_year": embedding_identity["embedding_year"],
            }
            temporary_sidecar.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")

            # Hard links provide atomic no-replace publication on the same volume.
            os.link(temporary_raster, output_path)
            published_raster = True
            os.link(temporary_sidecar, sidecar_path)
            published_sidecar = True
        except Exception:
            if published_sidecar:
                sidecar_path.unlink(missing_ok=True)
            if published_raster:
                output_path.unlink(missing_ok=True)
            raise
        finally:
            temporary_raster.unlink(missing_ok=True)
            temporary_sidecar.unlink(missing_ok=True)

    return {
        "output_raster": str(output_path),
        "sidecar": str(sidecar_path),
        "feature_contract": validated_training["feature_contract"],
        "feature_count": base_count + len(TESSERA_FEATURE_NAMES),
        "raster_sha256": output_hash,
        "resampling": "nearest",
    }


def main(argv: list[str] | None = None) -> int:
    """Build the experimental inference GeoTIFF from validated source rasters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentinel-raster", type=Path, required=True)
    parser.add_argument("--tessera-raster", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True,
                        help="manifest.json del ZIP de dataset Sentinel + TESSERA usado para entrenar")
    parser.add_argument("--raster-metadata-manifest", type=Path, required=True,
                        help="tessera_metadata.json creado por GeoTessera")
    parser.add_argument("--output-raster", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=256)
    args = parser.parse_args(argv)
    result = build_inference_stack(
        sentinel_raster=args.sentinel_raster,
        tessera_raster=args.tessera_raster,
        training_manifest=args.training_manifest,
        raster_metadata_manifest=args.raster_metadata_manifest,
        output_raster=args.output_raster,
        window_size=args.window_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
