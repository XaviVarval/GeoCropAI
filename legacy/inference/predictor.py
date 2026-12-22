"""DEPRECATED

Legacy inference predictor archived outside ``src/``.

Replaced by: ``src/inference_engine.py``
Deprecated on: 2026-07-12
Reason: inference now runs through the dedicated modern inference engine and facade entrypoints.
New location: ``legacy/inference/predictor.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# PREDICTOR.PY
# GeoCropAI Framework
# Predicción operacional sobre stack satelital
# Release 2.2 Stable
# ==========================================================

import warnings

import joblib
import numpy as np
import rasterio
import pandas as pd
import json
from datetime import datetime
from config import *


_DEPRECATION_WARNING_EMITTED = False


def _warn_deprecated() -> None:
    """Emit a single deprecation warning for the legacy predictor."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "src.predictor.py es una ruta legacy temporal. Usa src.inference_engine.py "
        "o GeoCropAI.run_inference().",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True



# ==========================================================
# CALCULAR ESTADÍSTICAS
# ==========================================================

def calculate_prediction_statistics(
    pred,

    resolution
):

    pixels_positive = int(
        np.count_nonzero(pred)
    )

    pixels_total = int(
        pred.size
    )

    pixel_size_x = abs(resolution[0])

    pixel_size_y = abs(resolution[1])

    # Si la resolución está en grados (EPSG:4326)
    if pixel_size_x < 1 and pixel_size_y < 1:

        pixel_area = PIXEL_AREA_DEFAULT

        pixel_size_x = 10

        pixel_size_y = 10

    else:

        pixel_area = pixel_size_x * pixel_size_y

    area_m2 = (
        pixels_positive *
        pixel_area
    )

    area_ha = (
        area_m2 /
        M2_TO_HA
    )

    area_km2 = (
        area_m2 /
        M2_TO_KM2
    )

    coverage = (
        pixels_positive /
        pixels_total
    ) * 100

    return {

        "pixels_positive": pixels_positive,

        "pixel_size_x": pixel_size_x,

        "pixel_size_y": pixel_size_y,

        "pixel_area": pixel_area,

        "pixels_total": pixels_total,

        "area_m2": area_m2,

        "area_ha": area_ha,

        "area_km2": area_km2,

        "coverage": coverage

    }

# ==========================================================
# CREAR RESUMEN DE PREDICCIÓN
# ==========================================================

def create_prediction_summary(
    stats,
    threshold,
    variables_modelo
):

    now = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    summary = {

        "framework": FRAMEWORK_NAME,

        "framework_version": FRAMEWORK_VERSION,

        "project_version": PROJECT_VERSION,

        "predictor_version": PREDICTOR_VERSION,

        "model_version": MODEL_VERSION,

        "model_status": MODEL_STATUS,

        "algorithm": ACTIVE_MODEL_ALGORITHM,

        "crop": CROP,

        "threshold": float(threshold),

        "variables": len(variables_modelo),

        "pixel_size_x": float(
            stats["pixel_size_x"]
        ),

        "pixel_size_y": float(
            stats["pixel_size_y"]
        ),

        "pixel_area": float(
            stats["pixel_area"]
        ),

        "pixels_total": int(
            stats["pixels_total"]
        ),

        "pixels_positive": int(
            stats["pixels_positive"]
        ),

        "surface_m2": float(
            stats["area_m2"]
        ),

        "surface_ha": float(
            stats["area_ha"]
        ),

        "surface_km2": float(
            stats["area_km2"]
        ),

        "coverage": float(
            stats["coverage"]
        ),

        "date": now

    }

    return summary

# ==========================================================
# EXPORTAR RESUMEN TXT
# ==========================================================

def save_prediction_summary_txt(summary):

    if not SAVE_PREDICTION_SUMMARY:

        return

    with open(

        PREDICTION_SUMMARY_TXT,

        "w",

        encoding="utf-8"

    ) as report:

        report.write("=" * 60 + "\n")
        report.write(f"{FRAMEWORK_NAME}\n")
        report.write("PREDICTION SUMMARY\n")
        report.write("=" * 60 + "\n\n")

        report.write(f"Framework           : {summary['framework']}\n")
        report.write(f"Versión Framework   : {summary['framework_version']}\n")
        report.write(f"Versión Predictor   : {summary['predictor_version']}\n")
        report.write(f"Versión Modelo      : {summary['model_version']}\n")
        report.write(f"Estado Modelo       : {summary['model_status']}\n")
        report.write(f"Algoritmo           : {summary['algorithm']}\n")
        report.write(f"Cultivo             : {summary['crop']}\n")
        report.write(f"Threshold           : {summary['threshold']:.2f}\n")
        report.write(f"Variables           : {summary['variables']}\n")

        report.write("\n")
        report.write("-" * 60 + "\n")

        report.write(f"Píxeles analizados  : {summary['pixels_total']:,}\n")
        report.write(f"Píxeles detectados  : {summary['pixels_positive']:,}\n")

        report.write(
            f"Resolución          : "
            f"{summary['pixel_size_x']} x "
            f"{summary['pixel_size_y']} m\n"
        )

        report.write(
            f"Área por píxel      : "
            f"{summary['pixel_area']:.2f} {AREA_UNIT}\n"
        )

        report.write(
            f"Superficie detectada: "
            f"{summary['surface_m2']:,.0f} {AREA_UNIT}\n"
        )

        report.write(
            f"Superficie detectada: "
            f"{summary['surface_ha']:.2f} {AREA_UNIT_HA}\n"
        )

        report.write(
            f"Superficie detectada: "
            f"{summary['surface_km2']:.4f} {AREA_UNIT_KM2}\n"
        )

        report.write(
            f"Cobertura           : "
            f"{summary['coverage']:.2f}%\n"
        )

        report.write("\n")
        report.write(f"Fecha               : {summary['date']}\n")

        report.write("\n")
        report.write("=" * 60 + "\n")

    print("\nResumen exportado:")

    print(PREDICTION_SUMMARY_TXT)

# ==========================================================
# EXPORTAR RESUMEN JSON
# ==========================================================

def save_prediction_summary_json(summary):

    if not SAVE_PREDICTION_SUMMARY:

        return

    with open(

        PREDICTION_SUMMARY_JSON,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            ensure_ascii=False

        )

    print("\nResumen JSON exportado:")

    print(PREDICTION_SUMMARY_JSON)

# ==========================================================
# FUNCIÓN PRINCIPAL
# ==========================================================

def main():
    _warn_deprecated()

    print("=" * 60)
    print("PREDICCIÓN OPERACIONAL")
    print("=" * 60)

    # ------------------------------------------------------
    # VALIDAR STACK
    # ------------------------------------------------------

    if not PREDICTION_STACK_FILE.exists():

        raise FileNotFoundError(

            f"\nNo existe el stack:\n{PREDICTION_STACK_FILE}"

        )

    # ------------------------------------------------------
    # CARGAR MODELO
    # ------------------------------------------------------

    print("\nCargando modelo...")

    modelo = joblib.load(ACTIVE_MODEL_FILE)

    variables_modelo = joblib.load(ACTIVE_VARIABLES_FILE)

    threshold = joblib.load(ACTIVE_THRESHOLD_FILE)

    print(f"Variables esperadas : {len(variables_modelo)}")

    print(f"Threshold óptimo    : {threshold:.2f}")

    # ------------------------------------------------------
    # ABRIR STACK
    # ------------------------------------------------------

    print("\nCargando stack raster...")

    with rasterio.open(PREDICTION_STACK_FILE) as src:

        profile = src.profile.copy()

        resolution = src.res

        band_names = list(src.descriptions)

        print(f"Bandas encontradas  : {len(band_names)}")

        stack = src.read()

    # ------------------------------------------------------
    # VALIDAR VARIABLES
    # ------------------------------------------------------

    indice_bandas = {

        nombre: i

        for i, nombre in enumerate(band_names)

    }

    faltantes = [

        v

        for v in variables_modelo

        if v not in indice_bandas

    ]

    if faltantes:

        raise ValueError(

            "El stack no contiene las siguientes variables:\n"

            + "\n".join(faltantes)

        )

    # ------------------------------------------------------
    # REORDENAR BANDAS
    # ------------------------------------------------------

    print("\nReordenando variables...")

    orden = [

        indice_bandas[v]

        for v in variables_modelo

    ]

    stack = stack[orden]

    # ------------------------------------------------------
    # MATRIZ PARA MACHINE LEARNING
    # ------------------------------------------------------

    n_bandas, alto, ancho = stack.shape

    print(f"Shape raster        : {stack.shape}")

    X = stack.reshape(

        n_bandas,

        alto * ancho

    ).T

    print(f"Matriz ML           : {X.shape}")

    # ------------------------------------------------------
    # LIMPIAR NaN
    # ------------------------------------------------------

    X = np.nan_to_num(

        X,

        nan=0,

        posinf=0,

        neginf=0

    )

    # ------------------------------------------------------
    # PREDICCIÓN
    # ------------------------------------------------------

    print("\nCalculando probabilidades...")

    X = pd.DataFrame(
        X,
        columns=variables_modelo
)

    prob = modelo.predict_proba(X)[:, 1]

    pred = (

        prob >= threshold

    ).astype(np.uint8)

    # ------------------------------------------------------
    # RECONSTRUIR RASTER
    # ------------------------------------------------------

    print("Reconstruyendo raster...")

    prob = prob.reshape(

        alto,

        ancho

    )

    pred = pred.reshape(

        alto,

        ancho

    )

    stats = calculate_prediction_statistics(
    pred,
    resolution
    )

    summary = create_prediction_summary(
        stats,
        threshold,
        variables_modelo
)

    save_prediction_summary_txt(summary)

    save_prediction_summary_json(summary)

 
    # ------------------------------------------------------
    # EXPORTAR MAPA DE PROBABILIDADES
    # ------------------------------------------------------

    print("\nExportando mapa de probabilidades...")

    profile.update(

        dtype="float32",

        count=1,

        compress="lzw"

    )

    with rasterio.open(

        PREDICTION_OUTPUT,

        "w",

        **profile

    ) as dst:

        dst.write(

            prob.astype(np.float32),

            1

        )

    # ------------------------------------------------------
    # EXPORTAR MAPA BINARIO
    # ------------------------------------------------------
    
    profile.update(
        dtype="uint8"
    )
    
    with rasterio.open(
        PREDICTION_BINARY,
        "w",
        **profile
    ) as dst:
    
        dst.write(
            pred,
            1
        )
    
    # ------------------------------------------------------
    # RESUMEN
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("PREDICCIÓN FINALIZADA")
    print("=" * 60)

    print(f"Modelo              : {ACTIVE_MODEL_FILE.name}")
    print(f"Versión modelo      : {MODEL_VERSION}")
    print(f"Algoritmo           : {ACTIVE_MODEL_ALGORITHM}")

    print()

    print(f"Threshold           : {summary['threshold']:.2f}")

    print()

    print(f"Píxeles analizados  : {summary['pixels_total']:,}")
    print(f"Píxeles detectados  : {summary['pixels_positive']:,}")

    print()

    print(f"Superficie          : {summary['surface_m2']:,.0f} {AREA_UNIT}")
    print(f"Superficie          : {summary['surface_ha']:.2f} {AREA_UNIT_HA}")
    print(f"Superficie          : {summary['surface_km2']:.4f} {AREA_UNIT_KM2}")
    print(f"Cobertura           : {summary['coverage']:.2f} %")

    print()

    print(f"Mapa                : {PREDICTION_OUTPUT.name}")
    print(f"TXT                 : {PREDICTION_SUMMARY_TXT.name}")
    print(f"JSON                : {PREDICTION_SUMMARY_JSON.name}")

    print("=" * 60)

# ==========================================================
# EJECUCIÓN
# ==========================================================

if __name__ == "__main__":

    main()
