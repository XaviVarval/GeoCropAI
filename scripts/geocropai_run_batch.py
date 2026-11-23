"""
Job batch de región completa vía GeoCropAI (única vía de inferencia
productiva tras eliminar el flujo interactivo por bbox — ver
INTEGRATION_GUIDE.md de GeoCropAI y el plan de integración).

Flujo (requiere un stack ya descargado localmente — ver Paso 0):

  0. (Manual, fuera de este script) `python -m scripts... run_build_stack`
     dentro de geocropai_vendor/ dispara la exportación asíncrona a Google
     Drive; descarga el .tif resultante a una ruta local antes de continuar.
  1. `run_inference.py` (subproceso, cwd=geocropai_vendor/) → raster de
     probabilidad + raster binario.
  2. `run_pipeline.py --no-inference` (subproceso) → vectorización +
     métricas geométricas + quality score + export GPKG/SHP/GeoJSON.
  3. Lee el GPKG resultante, calcula `confidence` por polígono (media de
     probabilidad vía zonal stats sobre el raster de probabilidad — GeoCropAI
     no calcula esta columna).
  4. Reemplaza (no acumula) las filas previas de la misma región+modelo en
     `parcelas` antes de insertar las nuevas.

Uso:
    python -m scripts.geocropai_run_batch \
        --stack-file /app/data/stacks/metropolitana_2024.tif \
        --model-file /app/models/checkpoints/candidates/<id>.pkl \
        --region "Metropolitana de Santiago"

`--model-file` acepta tanto los 3 pickles crudos de GeoCropAI (pasando
--variables-file/--threshold-file aparte) como un candidato ya importado por
`scripts/geocropai_import_model.py` (BaseCherryModel) — en este último caso
se extraen `.model`/`.feature_names` y el threshold óptimo del sidecar JSON.
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent.parent / "geocropai_vendor"


def _run(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, cwd=str(VENDOR_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} falló (código {proc.returncode}).\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise RuntimeError(f"Sin línea JSON válida en la salida de {cmd[1]}:\n{proc.stdout}")


def _resolve_model_artifacts(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """
    Devuelve (model_file, variables_file, threshold_file) crudos que espera
    InferenceEngine. Si --model-file es un candidato BaseCherryModel de
    Proyecto_2 (.pkl con dict {"model_type", "model", "feature_names", ...}),
    se re-empaquetan a 3 archivos temporales crudos; si ya son los 3 pickles
    crudos de GeoCropAI (--variables-file/--threshold-file dados), se usan
    directo.
    """
    # Rutas siempre absolutas: run_inference.py corre con cwd=geocropai_vendor/,
    # así que una ruta relativa (p.ej. "models/checkpoints/...") resolvería
    # ahí, no en /app donde vive este script.
    model_file_arg = Path(args.model_file).resolve()

    if args.variables_file and args.threshold_file:
        return model_file_arg, Path(args.variables_file).resolve(), Path(args.threshold_file).resolve()

    with open(model_file_arg, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict) or "model" not in data:
        raise ValueError(
            "--model-file no es un candidato BaseCherryModel de Proyecto_2 y no "
            "se dieron --variables-file/--threshold-file explícitos."
        )

    tmp_dir = model_file_arg.parent / "_geocropai_batch_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model_file = tmp_dir / "model.pkl"
    variables_file = tmp_dir / "variables.pkl"
    threshold_file = tmp_dir / "threshold.pkl"

    with open(model_file, "wb") as f:
        pickle.dump(data["model"], f)
    with open(variables_file, "wb") as f:
        pickle.dump(data["feature_names"], f)

    sidecar_path = model_file_arg.with_suffix(".json")
    threshold = 0.5
    if sidecar_path.exists():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        threshold = sidecar.get("optimal_threshold", 0.5)
    with open(threshold_file, "wb") as f:
        pickle.dump(float(threshold), f)

    return model_file, variables_file, threshold_file


def compute_confidence_per_polygon(gdf, probability_raster_path: str):
    """Media de probabilidad dentro de cada polígono (zonal stats simple)."""
    import numpy as np
    import rasterio
    from rasterio.mask import mask

    confidences = []
    with rasterio.open(probability_raster_path) as src:
        for geom in gdf.geometry:
            try:
                out_image, _ = mask(src, [geom], crop=True, nodata=src.nodata)
                band = out_image[0].astype("float64")
                valid = band[band != (src.nodata if src.nodata is not None else -9999.0)]
                confidences.append(float(np.mean(valid)) if valid.size else 0.0)
            except Exception:
                confidences.append(0.0)
    return confidences


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch de región completa vía GeoCropAI")
    parser.add_argument("--stack-file", required=True, help="Stack multibanda .tif ya descargado")
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--variables-file", default=None)
    parser.add_argument("--threshold-file", default=None)
    parser.add_argument("--region", required=True, help="Región a asignar en `parcelas`")
    parser.add_argument(
        "--model-version", default="geocropai_xgboost_batch_v1",
        help="Valor de parcelas.model_version para esta corrida (usado también para reemplazar corridas previas)",
    )
    args = parser.parse_args()

    model_file, variables_file, threshold_file = _resolve_model_artifacts(args)

    print("Paso 1/4: inferencia raster (InferenceEngine)...")
    inference_summary = _run([
        sys.executable, "run_inference.py",
        "--stack-file", args.stack_file,
        "--model-file", str(model_file),
        "--variables-file", str(variables_file),
        "--threshold-file", str(threshold_file),
    ])
    probability_output = inference_summary["probability_output"]
    print(f"  Inferencia OK: {inference_summary.get('area_positive_ha')} ha positivas (aprox).")

    print("Paso 2/4: vectorización + quality score (OperationalPipeline)...")
    pipeline_result = _run([sys.executable, "run_pipeline.py", "--no-inference"])
    gpkg_path = pipeline_result["final_products"]["gpkg"]
    print(f"  Vectorización OK: {pipeline_result.get('final_polygon_count')} polígonos -> {gpkg_path}")

    print("Paso 3/4: calculando confianza por polígono (zonal stats)...")
    import geopandas as gpd

    gdf = gpd.read_file(gpkg_path)
    gdf["confidence"] = compute_confidence_per_polygon(gdf, probability_output)

    polygons = [
        {
            "geometry": row.geometry,
            "confidence": float(row.confidence),
            "area_m2": float(getattr(row, "area_m2", 0.0)),
        }
        for row in gdf.to_crs(epsg=4326).itertuples()
    ]

    print(f"Paso 4/4: reemplazando corridas previas ({args.region}, {args.model_version}) e insertando {len(polygons)}...")
    from sqlalchemy import text

    from src.api.database import SessionLocal
    from src.api.repositories import parcelas_repository

    db = SessionLocal()
    try:
        db.execute(
            text("DELETE FROM parcelas WHERE region = :region AND model_version = :model_version"),
            {"region": args.region, "model_version": args.model_version},
        )
        db.commit()

        n_inserted = parcelas_repository.bulk_insert_polygons(
            db, polygons, model_version=args.model_version, region=args.region,
        )
    finally:
        db.close()

    print(f"\nCompletado: {n_inserted} polígonos insertados en `parcelas` (región={args.region!r}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
