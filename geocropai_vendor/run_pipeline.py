"""
Driver de OperationalPipeline (vectorización + métricas geométricas +
quality score + export GPKG/SHP/GeoJSON). Con --no-inference asume que
run_inference.py ya corrió y que config.PREDICTION_BINARY/ACTIVE_THRESHOLD_FILE
ya apuntan a un raster binario y threshold vigentes (exactamente el patrón
documentado en INTEGRATION_GUIDE.md para "ya generó o recibió el raster
binario activo").

Imprime a stdout el dict `final_products` (rutas de los archivos exportados).
"""

from __future__ import annotations

import argparse
import json
import sys

from operational_pipeline import OperationalPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline operacional GeoCropAI")
    parser.add_argument(
        "--no-inference",
        action="store_true",
        help="Omite la etapa de inferencia (asume PREDICTION_BINARY ya generado por run_inference.py)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    pipeline = OperationalPipeline(run_inference_stage=not args.no_inference)
    result = pipeline.run()

    print(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
