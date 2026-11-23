# ==========================================================
# CONFIG.PY
# PROYECTO GEOCROPAI
# Configuracion central del proyecto
# ==========================================================

from pathlib import Path

# ==========================================================
# 1. IDENTIDAD DEL PROYECTO
# ==========================================================

PROJECT_NAME = "GeoCropAI"
FRAMEWORK_NAME = "GeoCropAI Framework"
AUTHOR = "Javier Vargas Valencia"
INSTITUTION = "Centro Espacial Nacional"
COUNTRY = "Chile"

# ==========================================================
# 2. VERSIONES
# ==========================================================

FRAMEWORK_VERSION = "2.3.1"
PROJECT_VERSION = FRAMEWORK_VERSION  # Mantener alineado con el framework.
DATASET_VERSION = "2.0.0"
TRAINER_VERSION = "2.2.0"
PREDICTOR_VERSION = "2.2.1"
VALIDATION_VERSION = "2.3.1"
VECTORIZER_VERSION = "1.0.0"
MODEL_VERSION = "1.0.0"
MODEL_STATUS = "Published"

# ==========================================================
# 3. CONFIGURACION ACTIVA DE EJECUCION
# Cambiar habitualmente solo estas variables.
# ==========================================================

TRAINING_ALGORITHM = "XGBoost"
ACTIVE_MODEL_ALGORITHM = "XGBoost"
ALGORITHM = TRAINING_ALGORITHM  # Deprecated: mantener solo por compatibilidad temporal.
CROP = "CEREZO"
DATASET_NAME = "SECTOR_2_MOD_XGBOOST.csv"
PREDICTION_STACK_SEASON = 2023
PREDICTION_STACK_ASSET_ID = "projects/teledeteccion-497716/assets/METROPOLITANA_CEREZ_2023"
PREDICTION_STACK_NAME = "prediction_stack_METROPOLITANA_CEREZ_2023.tif"
DATASET_EXPORT_DESCRIPTION = "SECTOR_2_MOD_XGBOOST"
GROUND_TRUTH_NAME = "CEREZO_2023_RM" #GROUND_TRUTH PARA VALIDACIÓN SPACIAL

# ==========================================================
# 4. DIRECTORIOS BASE
# Normalmente no deberian cambiar, salvo migracion del proyecto.
# ==========================================================

ROOT = Path(__file__).parent
DATASETS_DIR = ROOT / "datasets"
MODELS_DIR = ROOT / "modelos"
STACKS_DIR = ROOT / "stacks"
RESULTS_DIR = ROOT / "resultados"
CURVES_DIR = RESULTS_DIR / "curvas"
METRICS_DIR = RESULTS_DIR / "metricas"
REPORTS_DIR = RESULTS_DIR / "reportes"
MAPS_DIR = RESULTS_DIR / "mapas"
VECTORS_DIR = RESULTS_DIR / "vectores"
PREDICTION_REPORT_DIR = RESULTS_DIR / "predicciones"
VALIDATION_DIR = RESULTS_DIR / "validacion"
LOGS_DIR = ROOT / "logs"
GROUND_TRUTH_DIR = ROOT / "ground_truth"

# ==========================================================
# 5. CREACION DE DIRECTORIOS
# No cambiar la logica de creacion.
# ==========================================================

for folder in [
    DATASETS_DIR,
    MODELS_DIR,
    STACKS_DIR,
    RESULTS_DIR,
    CURVES_DIR,
    METRICS_DIR,
    REPORTS_DIR,
    MAPS_DIR,
    VECTORS_DIR,
    PREDICTION_REPORT_DIR,
    VALIDATION_DIR,
    LOGS_DIR,
    GROUND_TRUTH_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================================================
# 6. EARTH ENGINE GENERAL
# Ajustar solo si cambia el proyecto o la resolucion base.
# ==========================================================

PROJECT_ID = "teledeteccion-497716"
S2_CLOUD_FILTER = 30
S2_SCALE = 10
S2_TILE_SCALE = 8

# ==========================================================
# 7. DATASET BUILDER
# Modificar con cuidado: afecta la generacion del dataset.
# ==========================================================

ASSET_ID = "projects/teledeteccion-497716/assets/SECTOR_2"
PUNTOS_POR_PREDIO = 17

# ==========================================================
# 8. DATASET Y ARCHIVOS DE ENTRENAMIENTO
# DATASET_NAME suele cambiar; las rutas derivadas no.
# ==========================================================

GROUND_TRUTH_FILE = GROUND_TRUTH_DIR / f"{GROUND_TRUTH_NAME}.shp"
DATASET = DATASETS_DIR / DATASET_NAME

# ==========================================================
# 9. DIVISION TRAIN / TEST
# Parametros habituales de experimentacion.
# ==========================================================

TEST_SIZE = 0.30
RANDOM_STATE = 42
SEED = RANDOM_STATE

# ==========================================================
# 10. SELECCION DE ALGORITMO
# Cambiar normalmente solo ALGORITHM en la seccion activa.
# ==========================================================

SUPPORTED_ALGORITHMS = [
    "RandomForest",
    "XGBoost",
    # "LightGBM"
]


def _validate_algorithm_name(algorithm_name: str, variable_name: str) -> str:
    """Validate that a configured algorithm exists in SUPPORTED_ALGORITHMS."""

    if algorithm_name not in SUPPORTED_ALGORITHMS:
        supported = ", ".join(SUPPORTED_ALGORITHMS)
        raise ValueError(
            f"{variable_name}='{algorithm_name}' no es valido. "
            f"Valores soportados: {supported}."
        )

    return algorithm_name


def _artifact_algorithm_token(algorithm_name: str) -> str:
    """Return the normalized token used in artifact filenames."""

    return algorithm_name.strip().lower()


def _build_model_artifact_paths(algorithm_name: str) -> tuple[Path, Path, Path]:
    """Build model, variables, and threshold paths for an algorithm."""

    validated_algorithm = _validate_algorithm_name(algorithm_name, "algorithm_name")
    algorithm_token = _artifact_algorithm_token(validated_algorithm)
    return (
        MODELS_DIR / f"{algorithm_token}_model.pkl",
        MODELS_DIR / f"{algorithm_token}_variables.pkl",
        MODELS_DIR / f"{algorithm_token}_threshold.pkl",
    )


TRAINING_ALGORITHM = _validate_algorithm_name(
    TRAINING_ALGORITHM,
    "TRAINING_ALGORITHM",
)
ACTIVE_MODEL_ALGORITHM = _validate_algorithm_name(
    ACTIVE_MODEL_ALGORITHM,
    "ACTIVE_MODEL_ALGORITHM",
)
DEFAULT_ALGORITHM = TRAINING_ALGORITHM

# ==========================================================
# 11. RANDOM FOREST
# Mantener separado de XGBoost.
# ==========================================================

RF_PARAMETERS = {
    "n_estimators": 500,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "bootstrap": True,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# ==========================================================
# 12. XGBOOST
# Mantener separado de Random Forest.
# ==========================================================

XGB_PARAMETERS = {
    # Parametros promovidos desde el experimento XGBoost validado.
    "n_estimators": 700,
    "max_depth": 8,
    "learning_rate": 0.07,
    "subsample": 0.8,
    "colsample_bytree": 1.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "eval_metric": "logloss",
    "reg_lambda": 3,
    "reg_alpha": 0.01,
    "min_child_weight": 3,
    "gamma": 0,
}

# ==========================================================
# 13. OPTIMIZACION DE THRESHOLD
# Parametros habituales durante validacion de modelos.
# ==========================================================

AUTO_OPTIMIZE_THRESHOLD = True
THRESHOLD_MIN = 0.00
THRESHOLD_MAX = 1.00
THRESHOLD_STEP = 0.01
OPTIMIZATION_METRIC = "F1"
DEFAULT_THRESHOLD = 0.50

# ==========================================================
# 14. PREDICTION STACK BUILDER
# Cambiar normalmente temporada, asset y descripcion de exportacion.
# ==========================================================

PREDICTION_STACK_BUFFER_METERS = 1000
PREDICTION_STACK_EXPORT_FOLDER = "EarthEngine"
PREDICTION_STACK_EXPORT_PREFIX = "prediction_stack_METROPOLITANA_CEREZ_2023"

# ==========================================================
# 15. PREDICTOR Y STACK DE ENTRADA
# PREDICTION_STACK_NAME suele cambiar; la ruta derivada no.
# ==========================================================

PREDICTION_STACK_FILE = STACKS_DIR / PREDICTION_STACK_NAME

# Compatibilidad con codigo que usa este nombre como stack de entrada.
STACK_TIF = PREDICTION_STACK_FILE

# ==========================================================
# 16. ARCHIVOS DEL MODELO
# Normalmente no deberian cambiar sin regenerar el pipeline.
# ==========================================================

MODEL_NAME = TRAINING_ALGORITHM
MODEL_EXTENSION = ".pkl"
TRAINING_MODEL_FILE, TRAINING_VARIABLES_FILE, TRAINING_THRESHOLD_FILE = (
    _build_model_artifact_paths(TRAINING_ALGORITHM)
)
ACTIVE_MODEL_FILE, ACTIVE_VARIABLES_FILE, ACTIVE_THRESHOLD_FILE = (
    _build_model_artifact_paths(ACTIVE_MODEL_ALGORITHM)
)
MODEL_FILE = TRAINING_MODEL_FILE
VARIABLES_FILE = TRAINING_VARIABLES_FILE
THRESHOLD_FILE = TRAINING_THRESHOLD_FILE
IMPORTANCE_FILE = METRICS_DIR / "importancia_variables.csv"

# ==========================================================
# 17. SALIDAS DE PREDICCION
# Rutas operacionales de salida del predictor.
# ==========================================================

PREDICTION_OUTPUT = MAPS_DIR / "prob_XGboost_METROPOLITANA_CEREZ_2023_v2.tif"
PREDICTION_BINARY = MAPS_DIR / "prediccion_XGboost_METROPOLITANA_CEREZ_2023_v2.tif"
PREDICTION_SUMMARY_TXT = PREDICTION_REPORT_DIR / "prediction_summary.txt"
PREDICTION_SUMMARY_JSON = PREDICTION_REPORT_DIR / "prediction_summary.json"
SAVE_PREDICTION_SUMMARY = True

# ==========================================================
# 18. VECTORIZACION
# Parametros propios del raster a poligonos.
# ==========================================================

MIN_POLYGON_PIXELS = 5
VECTOR_GPKG = VECTORS_DIR / "prediction_polygons.gpkg"
VECTOR_SHP = VECTORS_DIR / "prediction_polygons.shp"
VECTOR_GEOJSON = VECTORS_DIR / "prediction_polygons.geojson"
VECTORIZATION_SUMMARY_TXT = VECTORS_DIR / "vectorization_summary.txt"
VECTORIZATION_SUMMARY_JSON = VECTORS_DIR / "vectorization_summary.json"

# Runtime interno de vectorizacion operacional.
# V2 es la unica ruta operacional activa desde el cierre de Sprint 5.
# PredictionVectorizer V1 fue archivado en legacy/vectorization/ y ya no es
# fallback operativo. Configurar "v1" debe fallar temprano en OperationalPipeline.
VECTORIZER_RUNTIME = "v2"

# ==========================================================
# 19. PROCESAMIENTO ESPACIAL
# Ajustar con cuidado: impacta la geometria final.
# ==========================================================

ENABLE_MORPHOLOGY = True
MORPH_KERNEL_SIZE = 3
MORPH_OPENING_ITERATIONS = 1
MORPH_CLOSING_ITERATIONS = 1

ENABLE_DISSOLVE = True
DISSOLVE_DISTANCE_METERS = 10.0
DISSOLVE_BUFFER_RESOLUTION = 8

ENABLE_REMOVE_SMALL_HOLES = True
MIN_HOLE_AREA_M2 = 500.0

VALIDATE_GEOMETRIES = True
ENABLE_GEOMETRY_VALIDATION = VALIDATE_GEOMETRIES

ENABLE_REMOVE_SMALL_ISLANDS = True
MIN_ISLAND_AREA_M2 = 150.0

ENABLE_SIMPLIFY = True
SIMPLIFY_TOLERANCE = 3.0

# ==========================================================
# 20. METRICAS GEOMETRICAS Y QUALITY SCORE
# Cambiar solo despues de validar resultados espaciales.
# ==========================================================

ENABLE_SHAPE_FILTER = True
MIN_FILTER_AREA_M2 = 250.0
MAX_ASPECT_RATIO = 12.0
SHAPE_QUALITY_THRESHOLD = 45.0

SHAPE_SCORE_WEIGHTS = {
    "area": 0.20,
    "compactness": 0.30,
    "circularity": 0.25,
    "rectangularity": 0.15,
    "aspect_ratio": 0.10,
}

ENABLE_SHAPE_SCORE = True
SHAPE_MIN_AREA_M2 = 150.0
SHAPE_IDEAL_AREA_M2 = 1000.0
SHAPE_MIN_CIRCULARITY = 0.35
SHAPE_MAX_CIRCULARITY = 0.85
SHAPE_MIN_RECTANGULARITY = 0.55
SHAPE_MAX_RECTANGULARITY = 0.85
SHAPE_IDEAL_ASPECT_RATIO = 2.5

WEIGHT_AREA = 0.20
WEIGHT_COMPACTNESS = 0.20
WEIGHT_CIRCULARITY = 0.20
WEIGHT_RECTANGULARITY = 0.20
WEIGHT_ASPECT_RATIO = 0.20

# ==========================================================
# 21. VALIDACION ESPACIAL
# Salidas y artefactos de validacion.
# ==========================================================

GROUND_TRUTH_RASTER = VALIDATION_DIR / "ground_truth_raster.tif"
VALIDATION_MAP = VALIDATION_DIR / "validation_map.tif"
VALIDATION_SUMMARY_TXT = VALIDATION_DIR / "validation_summary.txt"
VALIDATION_SUMMARY_JSON = VALIDATION_DIR / "validation_summary.json"
VALIDATION_METRICS_CSV = VALIDATION_DIR / "validation_metrics.csv"
CONFUSION_MATRIX_CSV = VALIDATION_DIR / "confusion_matrix.csv"
POLYGON_STATS_FILE = VALIDATION_DIR / "polygon_statistics.csv"
SUMMARY_STATS_FILE = VALIDATION_DIR / "summary_statistics.csv"
SPATIAL_REPORT_FILE = VALIDATION_DIR / "spatial_report.txt"

# ==========================================================
# 22. EXPORTACIONES Y REPORTES
# Controles de guardado del framework.
# ==========================================================

THRESHOLD_TABLE = METRICS_DIR / "metricas_threshold_Sector_2.csv"
REPORT_FILE = REPORTS_DIR / "reporte_modelo_Sector_2.txt"

SAVE_MODEL = True
SAVE_VARIABLES = True
SAVE_THRESHOLD = True
SAVE_METRICS = True
SAVE_REPORT = True
SAVE_PLOTS = True

# ==========================================================
# 23. VISUALIZACION
# Parametros de salida grafica.
# ==========================================================

TOP_VARIABLES = 20
FIGURE_DPI = 300

# ==========================================================
# 24. LOGGING Y FORMATOS
# Ajustes generales de salida y trazabilidad.
# ==========================================================

VERBOSE = True
DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%H:%M:%S"
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# ==========================================================
# 25. UNIDADES Y CRS
# PROJECTED_CRS es el CRS operacional principal.
# ==========================================================

GEOGRAPHIC_CRS = "EPSG:4326"
PROJECTED_CRS = "EPSG:32719"
CRS = PROJECTED_CRS

AREA_UNIT = "m2"
AREA_UNIT_HA = "ha"
AREA_UNIT_KM2 = "km2"

M2_TO_HA = 10_000
M2_TO_KM2 = 1_000_000
PIXEL_AREA_DEFAULT = 100

CLASS_NAMES = {
    0: "No Cerezo",
    1: "Cerezo",
}

# ==========================================================
# 26. FUNCIONALIDADES FUTURAS
# Banderas reservadas para evolucion del framework.
# ==========================================================

USE_SENTINEL2 = True
USE_SENTINEL1 = False
USE_DEM = False
USE_TEXTURES = False
USE_SHAP = False

# ==========================================================
# 27. METADATA
# Informacion descriptiva del framework.
# ==========================================================

DESCRIPTION = (
    "Framework para clasificacion automatica "
    "de cultivos mediante imagenes satelitales."
)
LICENSE = "MIT"
LANGUAGE = "Python"
ML_LIBRARIES = [

    "scikit-learn",

    "xgboost"

]
