"""
Driver de inferencia raster GeoCropAI (InferenceEngine) sobre un stack ya
construido en disco. Acepta overrides de ruta por CLI para poder apuntar al
modelo importado en Proyecto_2 (models/checkpoints/candidates/*.pkl no
sirve aquí directamente: InferenceEngine espera los 3 pickles CRUDOS que
produce run_training.py, no el formato BaseCherryModel de Proyecto_2).

Imprime a stdout el summary JSON devuelto por InferenceEngine.run().
"""

from __future__ import annotations

import argparse
import json
import sys

import config
from inference_engine import InferenceEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferencia raster GeoCropAI")
    parser.add_argument("--stack-file", required=True, help="Ruta al stack multibanda (.tif)")
    parser.add_argument("--model-file", default=None, help="Default: config.ACTIVE_MODEL_FILE")
    parser.add_argument("--variables-file", default=None, help="Default: config.ACTIVE_VARIABLES_FILE")
    parser.add_argument("--threshold-file", default=None, help="Default: config.ACTIVE_THRESHOLD_FILE")
    parser.add_argument("--probability-output", default=None, help="Default: config.PREDICTION_OUTPUT")
    parser.add_argument("--binary-output", default=None, help="Default: config.PREDICTION_BINARY")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    engine = InferenceEngine(
        stack_file=args.stack_file,
        model_file=args.model_file or config.ACTIVE_MODEL_FILE,
        variables_file=args.variables_file or config.ACTIVE_VARIABLES_FILE,
        threshold_file=args.threshold_file or config.ACTIVE_THRESHOLD_FILE,
        probability_output=args.probability_output or config.PREDICTION_OUTPUT,
        binary_output=args.binary_output or config.PREDICTION_BINARY,
    )
    summary = engine.run()

    print(json.dumps(summary, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
