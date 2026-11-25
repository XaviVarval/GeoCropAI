#!/usr/bin/env python3
"""Add a pinned TESSERA v1.1/dClimate 2024 raster to a GeoCrop 60-band TIFF.

This runs outside the Python 3.11 production containers. GeoTessera requires
Python 3.12+. Only the source raster bounding box is queried from the public
TESSERA store; input pixels, labels and local file names are not uploaded.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds


STORE_URL = "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate"
DATASET_VERSION = "1.1-dclimate"
GEOTESSERA_VERSION = "0.11.1"
EXPECTED_CONTRACTS = {
    "cerezo_tessera_v1_1_dclimate_2024_128_v1": 128,
    "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1": 188,
}
EXPECTED_YEAR = 2024
SPECTRAL_BAND_COUNT = 60
TESSERA_BAND_NAMES = [f"TESSERA_{index:03d}" for index in range(1, 129)]
BLOCK_SIZE = 256
MAX_OUTPUT_BYTES = 3 * 1024 * 1024 * 1024


def raster_band_names(dataset: rasterio.DatasetReader) -> list[str]:
    names = []
    for index, description in enumerate(dataset.descriptions, start=1):
        name = str(description or "").strip()
        if not name:
            tags = {str(key).casefold(): str(value).strip() for key, value in dataset.tags(index).items()}
            name = next((tags[key] for key in ("band_name", "name", "long_name", "description") if tags.get(key)), "")
        names.append(name)
    return names


def model_manifest(bundle_path: Path | None, feature_manifest: Path | None) -> dict:
    if feature_manifest is not None:
        manifest = json.loads(feature_manifest.read_text(encoding="utf-8"))
    elif bundle_path is not None:
        with zipfile.ZipFile(bundle_path) as bundle:
            names = bundle.namelist()
            if len(names) != 2 or "manifest.json" not in names:
                raise ValueError("El ZIP debe ser un paquete portable GeoCropAI válido.")
            manifest = json.loads(bundle.read("manifest.json"))
        if manifest.get("format") != "geocropai-portable-model" or manifest.get("schema_version") != 1:
            raise ValueError("El paquete no usa el formato portable GeoCropAI compatible.")
    else:
        raise ValueError("Falta el manifiesto de variables del modelo.")
    contract = manifest.get("feature_contract")
    if contract not in EXPECTED_CONTRACTS:
        raise ValueError("El paquete no declara un contrato Tessera de este piloto.")
    if len(manifest.get("feature_names", [])) != EXPECTED_CONTRACTS[contract]:
        raise ValueError("El número de features del paquete no coincide con su contrato.")
    if manifest.get("classification_mode", "binary") not in {"binary", "multiclass"}:
        raise ValueError("El paquete declara un modo de clasificación no compatible con TESSERA.")
    return manifest


def validate_manifest_names(manifest: dict, source_names: list[str]) -> str:
    contract = manifest["feature_contract"]
    feature_names = manifest["feature_names"]
    if [name.casefold() for name in feature_names[-128:]] != [name.casefold() for name in TESSERA_BAND_NAMES]:
        raise ValueError("El paquete no usa los nombres ordenados TESSERA_001 a TESSERA_128.")
    if contract.endswith("_188_v1"):
        if len(source_names) != SPECTRAL_BAND_COUNT or any(not name for name in source_names):
            raise ValueError("Para el modelo combinado, el GeoTIFF debe declarar nombres en sus 60 bandas.")
        if [name.casefold() for name in feature_names[:SPECTRAL_BAND_COUNT]] != [name.casefold() for name in source_names]:
            raise ValueError("Las primeras 60 bandas del GeoTIFF no coinciden con el modelo combinado.")
        return "combined"
    return "tessera"


def output_profile(source: rasterio.DatasetReader, band_count: int) -> dict:
    return {
        "driver": "GTiff",
        "width": source.width,
        "height": source.height,
        "count": band_count,
        "crs": source.crs,
        "transform": source.transform,
        "dtype": "float32",
        "nodata": np.nan,
        "tiled": True,
        "blockxsize": BLOCK_SIZE,
        "blockysize": BLOCK_SIZE,
        "compress": "deflate",
        "predictor": 3,
        "BIGTIFF": "IF_SAFER",
    }


def report_progress(progress: float, stage: str) -> None:
    """Emit machine-readable progress events for the isolated worker."""
    print(
        "GEOCROP_PROGRESS:" + json.dumps(
            {"progress": max(0.0, min(1.0, progress)), "stage": stage},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tiff", type=Path, required=True, help="GeoTIFF Sentinel-2 + Sentinel-1 de 60 bandas que define la extensión y grilla.")
    parser.add_argument("--model-bundle", type=Path, help="Paquete portable .zip del modelo Tessera o combinado.")
    parser.add_argument("--feature-manifest", type=Path, help="Manifiesto interno con el contrato y las variables exactas del modelo.")
    parser.add_argument("--output", type=Path, required=True, help="Ruta nueva para el GeoTIFF de 128 o 188 bandas.")
    parser.add_argument("--scratch-root", type=Path, help="Directorio de trabajo temporal aislado para el worker.")
    parser.add_argument("--year", type=int, default=EXPECTED_YEAR)
    parser.add_argument("--allow-coordinate-transfer", action="store_true", help="Confirma la consulta local de coordenadas para leer bloques públicos de TESSERA; las solicitudes HTTP pueden revelar la zona consultada.")
    args = parser.parse_args()

    if args.year != EXPECTED_YEAR:
        parser.error(f"Este modelo solo es compatible con embeddings del año {EXPECTED_YEAR}.")
    if not args.source_tiff.is_file() or (args.model_bundle is None) == (args.feature_manifest is None):
        parser.error("Indica el GeoTIFF de entrada y exactamente un paquete portable o manifiesto del modelo.")
    if args.model_bundle is not None and not args.model_bundle.is_file():
        parser.error("No se encuentra el paquete portable del modelo.")
    if args.feature_manifest is not None and not args.feature_manifest.is_file():
        parser.error("No se encuentra el manifiesto de variables del modelo.")
    if args.output.exists():
        parser.error("El archivo de salida ya existe; indica una ruta nueva para evitar sobrescribir datos.")
    if importlib.metadata.version("geotessera") != GEOTESSERA_VERSION:
        parser.error(f"Instala exactamente geotessera=={GEOTESSERA_VERSION} en Python 3.12 o posterior.")

    manifest = model_manifest(args.model_bundle, args.feature_manifest)
    with rasterio.open(args.source_tiff) as source:
        if source.crs is None:
            parser.error("El GeoTIFF de entrada no declara CRS.")
        if source.count != SPECTRAL_BAND_COUNT:
            parser.error(f"Se requieren exactamente {SPECTRAL_BAND_COUNT} bandas Sentinel-2 + Sentinel-1.")
        if source.width <= 0 or source.height <= 0:
            parser.error("El GeoTIFF de entrada está vacío.")
        mode = validate_manifest_names(manifest, raster_band_names(source))
        output_band_count = EXPECTED_CONTRACTS[manifest["feature_contract"]]
        estimated_output_bytes = source.width * source.height * output_band_count * np.dtype("float32").itemsize
        if estimated_output_bytes > MAX_OUTPUT_BYTES:
            parser.error(
                "El GeoTIFF enriquecido superaría el límite de carga de GeoCropAI de 3 GiB "
                f"(estimación sin compresión: {estimated_output_bytes / (1024 ** 3):.2f} GiB). "
                "Divide la zona en imágenes menores."
            )
        west, south, east, north = transform_bounds(source.crs, "EPSG:4326", *source.bounds, densify_pts=21)
        if not all(math.isfinite(value) for value in (west, south, east, north)) or west >= east or south >= north:
            parser.error("No se pudo calcular una extensión geográfica válida para la imagen.")

        if not args.allow_coordinate_transfer:
            parser.error(
                "Se requiere --allow-coordinate-transfer. Las coordenadas se procesan localmente "
                "para leer los bloques públicos necesarios; las solicitudes HTTP pueden revelar "
                "la zona consultada, pero no se envían bandas ni etiquetas."
            )

        from geotessera import GeoTesseraZarr

        tessera = GeoTesseraZarr(store_url=STORE_URL)
        if EXPECTED_YEAR not in tessera.years:
            parser.error(f"La fuente Tessera no ofrece el año {EXPECTED_YEAR}.")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.scratch_root is not None:
            args.scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="geocrop-tessera-", dir=args.scratch_root) as temporary:
            report_progress(0.05, "Consultando bloques geográficos públicos de TESSERA")
            tessera_files = tessera.export_geotiffs(
                (west, south, east, north),
                EXPECTED_YEAR,
                temporary,
                strip_rows=128,
                compress="deflate",
            )
            if len(tessera_files) != 1:
                parser.error(
                    "El área cruza más de una zona UTM Tessera. Divide la imagen por zona UTM "
                    "y prepara cada GeoTIFF por separado."
                )
            report_progress(0.42, "Embeddings recibidos; alineando a la grilla del GeoTIFF")
            with rasterio.open(tessera_files[0]) as embeddings:
                if embeddings.count != 128:
                    parser.error(f"La fuente Tessera devolvió {embeddings.count} bandas; se esperaban 128.")
                if embeddings.crs is None:
                    parser.error("La imagen Tessera descargada no declara CRS.")
                feature_names = manifest["feature_names"]
                spectral_count = SPECTRAL_BAND_COUNT if mode == "combined" else 0
                output_fd, output_temporary_name = tempfile.mkstemp(
                    prefix=f".{args.output.name}.", suffix=".partial.tif", dir=args.output.parent
                )
                os.close(output_fd)
                output_temporary = Path(output_temporary_name)
                try:
                    with rasterio.open(output_temporary, "w", **output_profile(source, output_band_count)) as destination:
                        for band_index, band_name in enumerate(feature_names, start=1):
                            destination.set_band_description(band_index, band_name)
                        destination.update_tags(
                            GEOCROP_FEATURE_CONTRACT=manifest["feature_contract"],
                            TESSERA_DATASET_VERSION=DATASET_VERSION,
                            TESSERA_YEAR=str(EXPECTED_YEAR),
                            TESSERA_STORE_URL=STORE_URL,
                            GEOTESSERA_VERSION=GEOTESSERA_VERSION,
                            TESSERA_RESAMPLING="nearest",
                        )
                        with WarpedVRT(
                            embeddings,
                            crs=source.crs,
                            transform=source.transform,
                            width=source.width,
                            height=source.height,
                            resampling=Resampling.nearest,
                            src_nodata=np.nan,
                            nodata=np.nan,
                            dtype="float32",
                        ) as aligned:
                            for row in range(0, source.height, BLOCK_SIZE):
                                for col in range(0, source.width, BLOCK_SIZE):
                                    height = min(BLOCK_SIZE, source.height - row)
                                    width = min(BLOCK_SIZE, source.width - col)
                                    window = rasterio.windows.Window(col, row, width, height)
                                    if mode == "combined":
                                        spectral = source.read(
                                            indexes=list(range(1, SPECTRAL_BAND_COUNT + 1)),
                                            window=window,
                                            masked=True,
                                            out_dtype="float32",
                                        ).filled(np.nan)
                                        destination.write(
                                            spectral,
                                            indexes=list(range(1, SPECTRAL_BAND_COUNT + 1)),
                                            window=window,
                                        )
                                    embedding_block = aligned.read(window=window, masked=True).filled(np.nan)
                                    destination.write(
                                        embedding_block,
                                        indexes=list(range(spectral_count + 1, spectral_count + 129)),
                                        window=window,
                                    )
                                fraction = min(row + BLOCK_SIZE, source.height) / source.height
                                report_progress(
                                    0.42 + 0.53 * fraction,
                                    f"Alineando píxeles · filas {min(row + BLOCK_SIZE, source.height)}/{source.height}",
                                )
                    output_temporary.replace(args.output)
                except BaseException:
                    output_temporary.unlink(missing_ok=True)
                    raise

    report_progress(1.0, "GeoTIFF TESSERA listo")
    print(json.dumps({
        "output": str(args.output),
        "feature_contract": manifest["feature_contract"],
        "bands": EXPECTED_CONTRACTS[manifest["feature_contract"]],
        "year": EXPECTED_YEAR,
        "tessera_dataset": DATASET_VERSION,
        "mode": mode,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
