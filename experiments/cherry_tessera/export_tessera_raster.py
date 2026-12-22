"""Export the matching public TESSERA 1.1 raster over a Sentinel scene."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import rasterio
from rasterio.warp import transform_bounds

from src.models.feature_contracts import validate_tessera_dataset_manifest


def sentinel_bounds_wgs84(path: str | Path) -> tuple[float, float, float, float]:
    """Return the Sentinel raster bounds as a validated WGS84 bbox."""
    with rasterio.open(path) as raster:
        if raster.crs is None:
            raise ValueError("El GeoTIFF Sentinel debe declarar CRS para consultar TESSERA")
        west, south, east, north = transform_bounds(
            raster.crs,
            "EPSG:4326",
            *raster.bounds,
            densify_pts=21,
        )
    values = (west, south, east, north)
    if not all(map(lambda item: isinstance(item, (int, float)) and item == item, values)):
        raise ValueError("No se pudo transformar la extensión Sentinel a WGS84")
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("La extensión Sentinel no es una caja WGS84 válida o cruza el antimeridiano")
    return float(west), float(south), float(east), float(north)


def _manifest(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("No se pudo leer el manifest.json del dataset entrenado") from exc
    return validate_tessera_dataset_manifest(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentinel-raster", type=Path, required=True,
                        help="GeoTIFF multibanda con las 50 o 60 features Sentinel del contrato")
    parser.add_argument("--training-manifest", type=Path, required=True,
                        help="manifest.json extraído del paquete ZIP usado para entrenar")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="directorio nuevo para GeoTIFF(s) y tessera_metadata.json")
    parser.add_argument("--max-estimated-bytes", type=int, default=8 * 1024**3,
                        help="rechaza exportaciones cuyo tamaño GeoTIFF sin comprimir exceda este límite")
    parser.add_argument("--dry-run", action="store_true", help="muestra el tamaño estimado sin descargar embeddings")
    args = parser.parse_args(argv)
    if args.max_estimated_bytes < 1:
        parser.error("--max-estimated-bytes debe ser positivo")

    trained = _manifest(args.training_manifest)
    identity = trained["embedding_manifest"]
    west, south, east, north = sentinel_bounds_wgs84(args.sentinel_raster)
    # Geographic rectangles and projected raster bounds are not identical.
    # Request a small margin so reprojection does not clip boundary pixels.
    lat_pad = 100.0 / 111_000.0
    lon_pad = lat_pad / max(0.01, math.cos(math.radians(max(abs(south), abs(north)))))
    bbox = (max(-180.0, west - lon_pad), max(-90.0, south - lat_pad),
            min(180.0, east + lon_pad), min(90.0, north + lat_pad))
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise FileExistsError(f"La carpeta de salida existe y contiene datos; no se sobrescribe: {output_dir}")
    else:
        output_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        from geotessera import GeoTesseraZarr
        from geotessera.registry import zarr_store_url
    except ImportError as exc:
        raise RuntimeError(
            "GeoTessera no está instalado en este Python. Ejecuta este módulo en el entorno Python 3.12+ de investigación."
        ) from exc

    store_url = zarr_store_url(identity["dataset_version"], identity["dataset_variant"])
    client = GeoTesseraZarr(store_url)
    bbox_estimate = client.export_geotiffs(
        bbox,
        int(identity["embedding_year"]),
        output_dir,
        dry_run=True,
    )
    estimate_bytes = sum(int(item["uncompressed_bytes"]) for item in bbox_estimate)
    if estimate_bytes <= 0:
        raise ValueError("GeoTessera no encontró una zona con cobertura para esta escena")
    if estimate_bytes > args.max_estimated_bytes:
        raise ValueError(
            f"La exportación estima {estimate_bytes:,} bytes sin comprimir; el límite configurado es "
            f"{args.max_estimated_bytes:,}. Reduce el AOI antes de exportar."
        )

    if args.dry_run:
        print(json.dumps({
            "dataset_name": identity["dataset_name"],
            "embedding_year": identity["embedding_year"],
            "bbox_wgs84": list(bbox),
            "estimated_uncompressed_bytes": estimate_bytes,
            "dry_run": True,
        }, ensure_ascii=False, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    files = client.export_geotiffs(
        bbox,
        int(identity["embedding_year"]),
        output_dir,
        compress="lzw",
        strip_rows=128,
    )
    metadata_path = output_dir / "tessera_metadata.json"
    if not files or not metadata_path.is_file():
        raise RuntimeError("GeoTessera no produjo rasters y tessera_metadata.json completos")
    for raster_path in files:
        with rasterio.open(raster_path) as raster:
            if raster.count != 128 or raster.crs is None:
                raise RuntimeError(f"El raster exportado no tiene 128 bandas o CRS: {raster_path}")
            expected = [f"Tessera_Band_{index}" for index in range(128)]
            if list(raster.descriptions) != expected:
                raise RuntimeError(f"El orden/descripción de bandas no coincide con GeoTessera: {raster_path}")
    print(json.dumps({
        "dataset_name": identity["dataset_name"],
        "embedding_year": identity["embedding_year"],
        "bbox_wgs84": list(bbox),
        "estimated_uncompressed_bytes": estimate_bytes,
        "rasters": [str(Path(path).resolve()) for path in files],
        "raster_metadata_manifest": str(metadata_path.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
