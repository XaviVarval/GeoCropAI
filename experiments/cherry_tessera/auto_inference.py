"""Prepare an inference stack using the identity saved with a trained model."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import rasterio
from rasterio.warp import transform_bounds

from experiments.cherry_tessera.build_inference_stack import build_inference_stack, _validate_sentinel_descriptions
from src.models.feature_contracts import validate_tessera_dataset_manifest


def prepare_tessera_inference(sentinel_path, training_manifest, output_dir):
    """Download the model's embedding and build a validated, aligned stack."""
    sentinel = Path(sentinel_path)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = validate_tessera_dataset_manifest(training_manifest)
    base = manifest["feature_names"][:-128]
    with rasterio.open(sentinel) as source:
        if source.crs is None or source.count != len(base):
            raise ValueError("La imagen Sentinel no coincide con el número de bandas o carece de CRS.")
        _validate_sentinel_descriptions(source.descriptions, base)
        estimated_stack = source.width * source.height * (source.count + 128) * 4
    if shutil.disk_usage(root).free < estimated_stack * 2:
        raise RuntimeError("No hay espacio suficiente para construir el stack Sentinel + TESSERA.")
    python = os.environ.get("GEOCROPAI_TESSERA_PYTHON", sys.executable)
    with tempfile.TemporaryDirectory(prefix="tessera-preparacion-", dir=root) as tmp:
        work = Path(tmp)
        manifest_path = work / "training.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        export_dir = work / "export"
        command = [python, "-m", "experiments.cherry_tessera.export_tessera_raster",
                   "--sentinel-raster", str(sentinel), "--training-manifest", str(manifest_path),
                   "--output-dir", str(export_dir)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200, check=False)
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()[-2000:]
            raise RuntimeError(f"No se pudo obtener TESSERA para esta imagen: {detail}")
        rasters = list(export_dir.glob("*.tif")) + list(export_dir.glob("*.tiff"))
        if len(rasters) != 1:
            raise ValueError("La imagen requiere varias zonas TESSERA o no tiene cobertura; esta preparación admite una sola zona completa.")
        with rasterio.open(sentinel) as source, rasterio.open(rasters[0]) as embedding:
            bounds = transform_bounds(source.crs, embedding.crs, *source.bounds, densify_pts=21)
            eb = embedding.bounds
            tolerance = max(abs(embedding.res[0]), abs(embedding.res[1])) * 0.01
            if bounds[0] < eb.left - tolerance or bounds[1] < eb.bottom - tolerance or bounds[2] > eb.right + tolerance or bounds[3] > eb.top + tolerance:
                raise ValueError("TESSERA no cubre completamente la extensión de la imagen Sentinel.")
            estimate = source.width * source.height * (source.count + 128) * 4
        if shutil.disk_usage(root).free < estimate * 2:
            raise RuntimeError("No hay espacio suficiente para construir el stack Sentinel + TESSERA.")
        output = root / "sentinel_tessera.tif"
        build_inference_stack(sentinel_raster=sentinel, tessera_raster=rasters[0],
                              training_manifest=manifest_path,
                              raster_metadata_manifest=export_dir / "tessera_metadata.json",
                              output_raster=output)
        return output
