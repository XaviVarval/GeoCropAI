"""
Endpoints para subida y análisis de archivos shapefile.

Dos modos automáticos:
- CATASTRO: si hay columna ESPECIE/CULTIVO → entrena RF con datos reales,
            devuelve accuracy, precision, recall, F1 y comparación ground truth.
- ESPECTRAL: si el shapefile ya trae las 50 columnas GEE del modelo
             (típicamente porque pasó antes por /enrich/submit) → aplica el
             Random Forest multitemporal pre-entrenado.
- GENÉRICO:  fallback con features numéricas/geométricas (sin clasificación RF
             fiable si no calzan con las features del modelo).

Enriquecimiento Google Earth Engine (endpoints /enrich/*):
  - POST /enrich/submit  → limita a un job activo y guarda las cargas en un spool temporal
  - GET  /enrich/status/{job_id} → estado del job (pending/running/done/error) + resultado
  - DELETE /enrich/job/{job_id}  → elimina un job terminal; los jobs activos devuelven 409
"""

import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from loguru import logger
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from src.data.shapefile_processor import (
    VALID_EXTENSIONS,
    ShapefileProcessor,
    CHERRY_KEYWORDS,
)
from src.data.gee_common import SEASON_WINDOWS, BANDS, INDICES
from src.models.base import BaseCherryModel
from src.models.registry import DEFAULT_MODEL_TYPE, available_model_types, create_model, load_model
from src.api.database import SessionLocal, get_db
from src.api.repositories import parcelas_repository

router = APIRouter()

CONFIG_PATH = "config/model_config.yaml"


def _validate_model_type(model_type: str) -> str:
    """Valida `model_type` contra el registro (mismo criterio que /modelo/entrenar)."""
    if model_type not in available_model_types():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"model_type inválido: '{model_type}'. Disponibles: {available_model_types()}",
        )
    return model_type


def _catastro_hyperparams(model_type: str) -> dict:
    """Hiperparámetros por defecto del algoritmo (config/model_config.yaml) —
    mismos valores que precarga el Gestor de Modelos, para que el entrenamiento
    ad-hoc de modo CATASTRO sea consistente con /modelo/entrenar."""
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return dict(config.get("models", {}).get(model_type, {}))
    except Exception:
        return {}


def _persist_best_effort(
    db: Session,
    gdf,
    predictions: list,
    model_version: str,
    gee_feature_columns: list | None = None,
) -> int:
    """Persiste resultados a `parcelas` sin romper la respuesta del análisis
    si algo falla (decisión de diseño: el usuario siempre recibe su análisis
    aunque la escritura a DB falle — ver Fase 3 del plan)."""
    try:
        n = parcelas_repository.bulk_insert_from_shapefile(
            db, gdf, predictions,
            model_version=model_version,
            gee_feature_columns=gee_feature_columns,
        )
        logger.info(f"Persistidas {n} parcelas en la base de datos.")
        return n
    except Exception as exc:
        logger.warning(f"No se pudieron persistir las parcelas (la respuesta del análisis no se ve afectada): {exc}")
        try:
            db.rollback()
        except Exception:
            pass
        return 0


def _persist_verification_best_effort(
    db: Session,
    gdf,
    label_col: str | None,
    source_filename: str | None = None,
) -> int:
    """Persiste las geometrías ORIGINALES del shapefile (ground truth) en la
    "capa de verificación" (`parcelas_verificacion`), best-effort — nunca
    rompe la respuesta del análisis si falla."""
    if label_col is None:
        return 0
    try:
        n = parcelas_repository.bulk_insert_verification(
            db, gdf, label_col=label_col, source_filename=source_filename,
        )
        logger.info(f"Persistidas {n} geometrías en la capa de verificación.")
        return n
    except Exception as exc:
        logger.warning(f"No se pudo persistir la capa de verificación (la respuesta del análisis no se ve afectada): {exc}")
        try:
            db.rollback()
        except Exception:
            pass
        return 0

# ── Almacén en memoria de jobs de enriquecimiento ────────────────────────────
# Estructura: { job_id: {"status": "pending"|"running"|"done"|"error",
#                        "progress": [...], "result": {...}|None, "error": str|None} }
_ENRICH_JOBS: Dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
# Earth Engine credentials/state and legacy processing are process-global;
# keep the old enrichment path single-flight and bound its disk/RAM use.
MAX_CONCURRENT_ENRICH_JOBS = 1
_ENRICH_JOB_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_ENRICH_JOBS)

PRODUCTION_MODEL_PATH = Path("models/checkpoints/modelo_cerezo_rf.pkl")
DEMO_MODEL_PATH = Path("models/checkpoints/rf_demo.pkl")
DEFAULT_FEATURE_SUFFIX = "23"  # debe coincidir con el sufijo usado al entrenar (Fase 0)


def _gee_feature_names(suffix: str = DEFAULT_FEATURE_SUFFIX) -> list[str]:
    """Nombres de las 50 columnas GEE (mismo esquema que el dataset de entrenamiento)."""
    names = []
    for season in SEASON_WINDOWS:
        names.extend(f"{b}_{season}{suffix}" for b in BANDS)
    for season in SEASON_WINDOWS:
        names.extend(f"{idx}_{season}{suffix}" for idx in INDICES)
    return names


def _generate_synthetic_gee_training_data(n_samples: int = 2000, random_state: int = 42):
    """Datos sintéticos con el mismo esquema de 50 columnas GEE, solo para demo/fallback
    cuando todavía no existe el modelo real entrenado (models/checkpoints/modelo_cerezo_rf.pkl)."""
    rng = np.random.default_rng(random_state)
    feature_names = _gee_feature_names()
    n_features = len(feature_names)

    n_cherry = n_samples // 2
    n_other = n_samples - n_cherry
    cherry = rng.uniform(0.2, 0.5, size=(n_cherry, n_features))
    other = rng.uniform(0.05, 0.35, size=(n_other, n_features))

    X = np.vstack([cherry, other]).astype(np.float32)
    y = np.concatenate([np.ones(n_cherry), np.zeros(n_other)])

    shuffle_idx = rng.permutation(n_samples)
    return X[shuffle_idx], y[shuffle_idx], feature_names


def _get_spectral_rf_model() -> BaseCherryModel:
    """Carga el modelo de producción (Fase 0) — cualquier algoritmo registrado
    (Random Forest, XGBoost, ...), según lo último promovido desde el Gestor
    de Modelos; si no existe, genera un demo Random Forest con el mismo
    esquema de 50 features GEE para que la API no falle, dejando claro en el
    log que NO es el modelo de producción."""
    if PRODUCTION_MODEL_PATH.exists():
        return load_model(PRODUCTION_MODEL_PATH)

    logger.warning(
        f"Modelo de producción no encontrado en {PRODUCTION_MODEL_PATH}. "
        "Generando modelo DEMO con datos sintéticos (NO usar en producción). "
        "Entrenar con: python -m src.models.train"
    )
    if DEMO_MODEL_PATH.exists():
        return load_model(DEMO_MODEL_PATH)

    X, y, feature_names = _generate_synthetic_gee_training_data(n_samples=2000)
    model = create_model("random_forest")
    model.train(X, y, feature_names=feature_names)
    DEMO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(DEMO_MODEL_PATH)
    return model


# Etiquetas legibles por `model_type` (coincide con el mapeo usado en el
# Gestor de Modelos del dashboard) — evita hardcodear "Random Forest" en las
# respuestas de estos endpoints cuando el modelo de producción promovido
# puede ser cualquier algoritmo registrado.
_MODEL_TYPE_LABELS = {"random_forest": "Random Forest", "xgboost": "XGBoost"}


def _model_label(model: BaseCherryModel) -> str:
    """Nombre legible del algoritmo realmente cargado (para campos informativos)."""
    return _MODEL_TYPE_LABELS.get(model.model_type, model.model_type)


def _model_version_tag(model: BaseCherryModel) -> str:
    """Identificador persistido en `parcelas.model_version` — refleja el
    algoritmo real en vez de asumir siempre Random Forest, para que el
    dashboard (p.ej. la Vista Táctica 3D) muestre el modelo que efectivamente
    generó cada detección."""
    return f"{model.model_type}_gee_v1"


def _align_features_to_model(features_df, model: BaseCherryModel):
    """
    Verifica que `features_df` contenga todas las columnas que el modelo espera
    (`model.feature_names`) y las reordena de acuerdo a ese orden.

    Lanza HTTPException 422 con un mensaje accionable si faltan columnas — esto
    ocurre cuando el shapefile subido no pasó antes por /enrich/submit (GEE) y
    por lo tanto no tiene las 50 columnas multitemporales del modelo.
    """
    missing = [c for c in model.feature_names if c not in features_df.columns]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "El shapefile no contiene las features espectrales que el modelo "
                f"requiere (faltan {len(missing)} de {len(model.feature_names)}, "
                f"ej.: {missing[:5]}). Este shapefile debe enriquecerse primero vía "
                "POST /upload/enrich/submit (Google Earth Engine) antes de poder "
                "clasificarse en modo espectral."
            ),
        )
    return features_df[model.feature_names]


def _train_catastro_rf(
    X: np.ndarray, y: np.ndarray, feature_names: list,
    model_type: str = DEFAULT_MODEL_TYPE,
) -> tuple:
    """
    Entrena un modelo (Random Forest o XGBoost, según `model_type`) con datos
    de catastro real (ground truth disponible en el shapefile subido). Split
    80/20 estratificado. Devuelve el modelo entrenado, métricas, probabilidades
    completas y los índices de test.

    Antes esto SIEMPRE entrenaba un RandomForestClassifier de sklearn a mano,
    sin importar qué algoritmo estuviera promovido en el Gestor de Modelos —
    usa `create_model()` (mismo registro que /modelo/entrenar) para que el
    usuario pueda elegir el algoritmo también en este flujo ad-hoc.
    """
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)),
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = create_model(model_type, **_catastro_hyperparams(model_type))
    model.train(X_train, y_train, feature_names=feature_names)
    eval_metrics = model.evaluate(X_test, y_test)

    top_features = sorted(
        model.get_feature_importances().items(), key=lambda x: -x[1]
    )[:10]

    metrics = {
        "accuracy":  round(eval_metrics["accuracy"], 4),
        "precision": round(eval_metrics["precision"], 4),
        "recall":    round(eval_metrics["recall"], 4),
        "f1_score":  round(eval_metrics["f1_score"], 4),
        "n_train":   int(len(X_train)),
        "n_test":    int(len(X_test)),
        "confusion_matrix": eval_metrics["confusion_matrix"],
        "top_features": [
            {"feature": name, "importance": round(float(imp), 4)}
            for name, imp in top_features
        ],
        "model_type": model_type,
    }

    logger.info(
        f"{_model_label(model)} catastro entrenado → accuracy={metrics['accuracy']:.3f}  "
        f"F1={metrics['f1_score']:.3f}  train={metrics['n_train']}  test={metrics['n_test']}"
    )

    all_probs = model.predict_proba(X)
    return model, metrics, all_probs, idx_test


@router.post("/shapefile", summary="Analizar shapefile con el algoritmo elegido (Random Forest o XGBoost)")
async def upload_and_analyze_shapefile(
    files: List[UploadFile] = File(
        ...,
        description=(
            "Archivos del shapefile (.zip o individuales: .shp, .dbf, .prj, .shx, .cpg, .qmd)."
        ),
    ),
    model_type: str = DEFAULT_MODEL_TYPE,
    db: Session = Depends(get_db),
):
    """
    Recibe un shapefile de parcelas agrícolas y clasifica cada geometría
    como cerezo / no-cerezo.

    **Modo automático:**
    - **Catastro** (columna ESPECIE/CULTIVO): entrena `model_type` con datos
      reales de este shapefile → accuracy + F1.
    - **Espectral** (NDVI/NDRE/bandas): aplica el modelo pre-entrenado
      actualmente en producción (ver Gestor de Modelos) — `model_type` no
      aplica aquí, ya que este modo clasifica con un checkpoint ya
      entrenado, no entrena uno nuevo.
    - **Genérico** (fallback): features numéricas/geométricas.
    """
    model_type = _validate_model_type(model_type)

    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Se debe subir al menos un archivo.",
        )

    invalid = [
        f.filename or "(sin nombre)" for f in files
        if not f.filename or Path(f.filename).suffix.lower() not in VALID_EXTENSIONS
    ]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Extensión(es) no permitida(s): {invalid}. Permitidas: {sorted(VALID_EXTENSIONS)}",
        )
    filenames = [Path(f.filename or "").name for f in files]
    if len({name.casefold() for name in filenames}) != len(filenames):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="El envío contiene nombres de archivo repetidos.",
        )

    processor = ShapefileProcessor()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for upload in files:
            dest = tmp_path / Path(upload.filename).name
            content = await upload.read()
            dest.write_bytes(content)

        try:
            zip_files = list(tmp_path.glob("*.zip"))
            if zip_files:
                gdf = processor.load_from_zip_path(zip_files[0])
            else:
                gdf = processor.load_from_upload_dir(tmp_path)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
        except Exception:
            logger.exception("Error al leer el shapefile")
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="Error interno al leer el shapefile.")

        # ── Detectar modo ──────────────────────────────────────────────
        label_col = processor.detect_label_column(gdf)

        # ── MODO CATASTRO ──────────────────────────────────────────────
        if label_col is not None:
            logger.info(f"Modo CATASTRO (columna: {label_col!r})")
            try:
                features_df, labels, meta = processor.build_catastro_features(gdf)
            except Exception:
                logger.exception("Error al construir features catastro")
                raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                    detail="Error interno al procesar el catastro.")

            X = features_df.values.astype(np.float32)
            feature_names = list(features_df.columns)

            if len(np.unique(labels)) < 2:
                # Solo una clase → no se puede entrenar RF
                predictions_all = [{"is_cherry": False, "confidence": 0.05}] * len(labels)
                train_metrics = None
                idx_test = np.array([], dtype=int)
            else:
                try:
                    _model, train_metrics, all_probs, idx_test = _train_catastro_rf(
                        X, labels, feature_names, model_type=model_type,
                    )
                except Exception:
                    logger.exception("Error al entrenar modelo catastro")
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                        detail="Error interno al entrenar el modelo.")

                predictions_all = [
                    {
                        "is_cherry":   bool(p >= 0.5),
                        "confidence":  round(float(p), 4),
                        "in_test_set": bool(i in idx_test),
                    }
                    for i, p in enumerate(all_probs)
                ]

            info = processor.get_info(gdf)
            result_features = processor.to_result_features(
                gdf, predictions_all, label_col=label_col
            )
            _persist_best_effort(
                db, gdf, predictions_all,
                model_version=f"catastro_{model_type}_ondemand",
            )
            _persist_verification_best_effort(
                db, gdf, label_col=label_col,
                source_filename=files[0].filename if files else None,
            )

            n_pred_cherry = sum(1 for p in predictions_all if p["is_cherry"])
            avg_conf = float(np.mean([p["confidence"] for p in predictions_all]))

            # Accuracy sobre el dataset completo
            gt_arr   = np.array([r.get("ground_truth_cherry", False) for r in result_features])
            pred_arr = np.array([r["is_cherry"] for r in result_features])
            full_acc = round(float((gt_arr == pred_arr).mean()), 4)

            # Distribución de especies
            especies = meta.get("especies", {})
            cherry_species = {k: v for k, v in especies.items()
                              if any(kw in k.upper() for kw in CHERRY_KEYWORDS)}
            other_species  = {k: v for k, v in especies.items()
                              if not any(kw in k.upper() for kw in CHERRY_KEYWORDS)}

            area_col = meta.get("area_column")
            return {
                "status":          "ok",
                "modo":            "catastro",
                "shapefile_info":  info,
                "columna_especie": label_col,
                "catastro_stats": {
                    "total_parcelas":          len(gdf),
                    "parcelas_cerezo_real":    int(meta["n_cherry"]),
                    "parcelas_no_cerezo_real": int(meta["n_no_cherry"]),
                    "superficie_total_ha":     round(float(gdf[area_col].sum()), 2) if area_col else None,
                    "superficie_cerezo_ha":    round(float(meta["superficie_cherry_ha"]), 2),
                    "especies_cerezo":         cherry_species,
                    "otras_especies":          other_species,
                },
                "metricas_entrenamiento":    train_metrics,
                "accuracy_dataset_completo": full_acc,
                "features_del_modelo":       feature_names,
                "modelo":                    f"{_MODEL_TYPE_LABELS.get(model_type, model_type)} "
                                              "entrenado con datos reales del shapefile",
                "resumen_prediccion": {
                    "total_geometrias":   len(predictions_all),
                    "cerezos_detectados": n_pred_cherry,
                    "no_cerezos":         len(predictions_all) - n_pred_cherry,
                    "confianza_promedio": round(avg_conf, 4),
                },
                "resultados": result_features,
            }

        # ── MODO ESPECTRAL / GENÉRICO ──────────────────────────────────
        else:
            logger.info("Modo ESPECTRAL/GENÉRICO")
            try:
                features_df, found_direct, derived, imputed_zero, strategy = \
                    processor.extract_features(gdf)
            except Exception:
                logger.exception("Error al extraer features")
                raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                    detail="Error interno al extraer features del shapefile.")

            try:
                model = _get_spectral_rf_model()
            except Exception:
                logger.exception("Error al cargar el modelo RF de producción")
                raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                    detail="Error interno al cargar el modelo.")

            features_aligned = _align_features_to_model(features_df, model)
            X = features_aligned.values.astype(np.float32)
            probabilities = model.predict_proba(X)
            predictions = [
                {"is_cherry": bool(p >= 0.5), "confidence": round(float(p), 4)}
                for p in probabilities
            ]

            info = processor.get_info(gdf)
            result_features = processor.to_result_features(gdf, predictions)
            _persist_best_effort(
                db, gdf, predictions,
                model_version=_model_version_tag(model),
                gee_feature_columns=model.feature_names,
            )
            n_cherry = sum(1 for p in predictions if p["is_cherry"])
            avg_conf = float(np.mean([p["confidence"] for p in predictions]))

            _strat_msg = {
                "spectral_direct":      "Índices espectrales detectados directamente.",
                "spectral_derived":     "Índices derivados desde bandas disponibles.",
                "numeric_or_geometric": "Columnas numéricas/geométricas usadas como proxy.",
                "zeros_only":           "Sin datos útiles. Solo geometría.",
            }
            return {
                "status":                   "ok",
                "modo":                     "espectral",
                "shapefile_info":           info,
                "estrategia_features":      strategy,
                "estrategia_descripcion":   _strat_msg.get(strategy, ""),
                "features_directas":        found_direct,
                "features_derivadas":       derived,
                "features_imputadas_con_0": imputed_zero,
                "columnas_shapefile":       info.get("columnas", []),
                "modelo":                   f"{_model_label(model)} pre-entrenado (datos sintéticos)",
                "aviso_model_type": (
                    f"Pediste '{model_type}' pero el modo espectral siempre clasifica con el "
                    f"modelo actualmente en producción ('{model.model_type}') — no entrena uno "
                    f"nuevo. Para usar '{model_type}' aquí, promuévelo primero desde el Gestor "
                    "de Modelos."
                ) if model.model_type != model_type else None,
                "resumen": {
                    "total_geometrias":   len(predictions),
                    "cerezos_detectados": n_cherry,
                    "no_cerezos":         len(predictions) - n_cherry,
                    "confianza_promedio": round(avg_conf, 4),
                },
                "resultados": result_features,
            }


@router.get("/info", summary="Formatos aceptados y modos de análisis")
async def upload_info():
    from src.data.shapefile_processor import COLUMN_ALIASES, LABEL_COLUMN_ALIASES
    return {
        "formatos_aceptados": sorted(VALID_EXTENSIONS),
        "modos_de_analisis": {
            "catastro": {
                "descripcion":      "Activo cuando se detecta columna de especie/cultivo",
                "columnas_detectadas": LABEL_COLUMN_ALIASES[:8],
                "keywords_cerezo":  CHERRY_KEYWORDS,
                "resultado":        "Entrena RF real → accuracy, F1, precision, recall",
            },
            "espectral": {
                "descripcion": "Activo cuando el shapefile ya trae las 50 columnas GEE del modelo (vía /enrich/submit)",
                "features":    _gee_feature_names(),
                "resultado":   "Aplica el Random Forest multitemporal pre-entrenado",
            },
        },
    }


@router.post(
    "/enrich/submit",
    summary="Enviar shapefile para enriquecimiento multitemporal (Google Earth Engine, asíncrono)",
    status_code=status.HTTP_202_ACCEPTED,
)
async def enrich_submit(
    files: List[UploadFile] = File(
        ...,
        description="Shapefile (.zip o archivos individuales) a enriquecer con Google Earth Engine.",
    ),
    date_reference_year: int = 2024,
    feature_suffix: str = DEFAULT_FEATURE_SUFFIX,
    model_type: str = DEFAULT_MODEL_TYPE,
):
    """
    Acepta el shapefile, lanza el enriquecimiento en un hilo background y devuelve
    un ``job_id`` inmediatamente. Consulta el estado con ``GET /enrich/status/{job_id}``.

    ``date_reference_year`` controla qué ciclo agrícola real se consulta en
    Sentinel-2 (debe ser un ciclo ya completo). ``feature_suffix`` debe coincidir
    con el sufijo usado al entrenar el modelo (por defecto "23", ver Fase 0).
    ``model_type`` aplica solo en modo CATASTRO (entrenamiento ad-hoc); en modo
    ESPECTRAL siempre se usa el modelo actualmente en producción.
    """
    model_type = _validate_model_type(model_type)

    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Se debe subir al menos un archivo.",
        )

    filenames = []
    for uploaded_file in files:
        raw_filename = uploaded_file.filename
        if not raw_filename or "\x00" in raw_filename:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Cada archivo debe tener un nombre válido.",
            )
        # Flatten client-supplied paths (including Windows separators) before
        # creating files in the private job spool directory.
        filename = raw_filename.replace("\\", "/").rsplit("/", 1)[-1]
        if filename in {"", ".", ".."}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Cada archivo debe tener un nombre válido.",
            )
        filenames.append(filename)

    if len({filename.casefold() for filename in filenames}) != len(filenames):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="El envío contiene nombres de archivo duplicados.",
        )

    invalid = [
        filename for filename in filenames
        if Path(filename).suffix.lower() not in VALID_EXTENSIONS
    ]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Extensión(es) no permitida(s): {invalid}. Permitidas: {sorted(VALID_EXTENSIONS)}",
        )

    if not _ENRICH_JOB_SLOTS.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Ya hay un trabajo de enriquecimiento activo.",
        )

    job_id = str(uuid.uuid4())
    job_dir = None
    job_registered = False
    worker_started = False
    try:
        # El job no se publica hasta que todos los archivos estén completos en disco.
        job_dir = Path(tempfile.mkdtemp(prefix=f"geocropai-enrich-{job_id}-"))
        files_data = []
        for f, filename in zip(files, filenames, strict=True):
            file_path = job_dir / filename
            with file_path.open("wb") as destination:
                while chunk := await f.read(1024 * 1024):
                    destination.write(chunk)
            files_data.append((filename, file_path))

        with _JOBS_LOCK:
            _ENRICH_JOBS[job_id] = {
                "status":   "pending",
                "progress": [],
                "result":   None,
                "error":    None,
            }
            job_registered = True

        # Lanzar en hilo background para no bloquear el event loop de FastAPI.
        thread = threading.Thread(
            target=_run_enrich_job,
            args=(job_id, files_data, date_reference_year, feature_suffix, job_dir, model_type),
            daemon=True,
        )
        thread.start()
        worker_started = True
    except BaseException:
        if not worker_started:
            if job_registered:
                with _JOBS_LOCK:
                    _ENRICH_JOBS.pop(job_id, None)
            if job_dir is not None:
                try:
                    shutil.rmtree(job_dir)
                except FileNotFoundError:
                    pass
                except Exception:
                    logger.exception(f"[job {job_id[:8]}] Error al limpiar el spool tras fallar el envío")
            _ENRICH_JOB_SLOTS.release()
        raise

    return {"job_id": job_id, "status": "pending"}


@router.get("/enrich/status/{job_id}", summary="Estado del job de enriquecimiento")
async def enrich_status(job_id: str):
    """
    Devuelve el estado actual del job:
    - ``pending`` / ``running``: todavía procesando, incluye lista ``progress``
    - ``done``: completado, incluye ``result`` con el análisis completo
    - ``error``: falló, incluye ``error`` con el mensaje
    """
    with _JOBS_LOCK:
        job = _ENRICH_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' no encontrado.")
    return {
        "job_id":   job_id,
        "status":   job["status"],
        "progress": job["progress"],
        "result":   job["result"],
        "error":    job["error"],
    }


@router.delete("/enrich/job/{job_id}", summary="Eliminar job de enriquecimiento")
async def enrich_delete(job_id: str):
    """Libera el resultado del job de memoria."""
    with _JOBS_LOCK:
        job = _ENRICH_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' no encontrado.")
        if job["status"] in {"pending", "queued", "running", "cancelling"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No se puede eliminar un trabajo de enriquecimiento activo.",
            )
        _ENRICH_JOBS.pop(job_id)
    return {"job_id": job_id, "deleted": True}


def _run_enrich_job(
    job_id: str,
    files_data: list[tuple[str, Path]],
    date_reference_year: int,
    feature_suffix: str,
    job_dir: Path,
    model_type: str = DEFAULT_MODEL_TYPE,
) -> None:
    """Ejecutado en un hilo separado. Actualiza _ENRICH_JOBS[job_id] con el progreso."""
    def _set(key, value):
        with _JOBS_LOCK:
            _ENRICH_JOBS[job_id][key] = value

    def _append_progress(msg: str):
        with _JOBS_LOCK:
            _ENRICH_JOBS[job_id]["progress"].append(msg)
        logger.info(f"[job {job_id[:8]}] {msg}")

    terminal_status = "error"
    terminal_error = None
    db_session = None
    try:
        from src.data.gee_enricher import GEESpectralEnricher

        _set("status", "running")
        _append_progress("Iniciando pipeline de enriquecimiento…")

        # Sesión de DB propia: este hilo corre fuera del ciclo de vida del
        # request, no puede reusar la sesión request-scoped de FastAPI.
        db_session = SessionLocal()
        processor = ShapefileProcessor()
        zip_files = [path for _, path in files_data if path.suffix.lower() == ".zip"]
        if zip_files:
            gdf = processor.load_from_zip_path(zip_files[0])
        else:
            gdf = processor.load_from_upload_dir(job_dir)

        _append_progress(f"Shapefile cargado: {len(gdf)} geometrías · CRS {gdf.crs}")

        # Enriquecimiento multitemporal (Google Earth Engine)
        _append_progress(
            f"Construyendo composites multitemporales GEE (ciclo {date_reference_year}, "
            f"sufijo '{feature_suffix}')…"
        )
        enricher = GEESpectralEnricher(
            date_reference_year=date_reference_year,
            feature_suffix=feature_suffix,
        )
        # Earth Engine mantiene credenciales globales en este proceso. No
        # permitir que este flujo legacy se solape con OAuth de otro usuario.
        from src.data.gee_common import GEE_OPERATION_LOCK
        with GEE_OPERATION_LOCK:
            gdf_enriched, scene_meta = enricher.enrich(gdf, progress_cb=_append_progress)
        cols_added = [c for c in gdf_enriched.columns if c not in gdf.columns and c != "geometry"]
        _append_progress(f"Índices calculados: {cols_added}")

        # Análisis RF
        label_col = processor.detect_label_column(gdf_enriched)
        info = processor.get_info(gdf_enriched)

        if label_col is not None:
            _append_progress(f"Modo CATASTRO detectado (columna: {label_col!r})")
            features_df, labels, meta = processor.build_catastro_features(gdf_enriched)
            X = features_df.values.astype(np.float32)
            feature_names = list(features_df.columns)

            if len(np.unique(labels)) >= 2:
                _append_progress(
                    f"Entrenando {_MODEL_TYPE_LABELS.get(model_type, model_type)} "
                    "con features espectrales…"
                )
                _model, train_metrics, all_probs, idx_test = _train_catastro_rf(
                    X, labels, feature_names, model_type=model_type,
                )
                predictions_all = [
                    {
                        "is_cherry":   bool(p >= 0.5),
                        "confidence":  round(float(p), 4),
                        "in_test_set": bool(i in idx_test),
                    }
                    for i, p in enumerate(all_probs)
                ]
            else:
                predictions_all = [{"is_cherry": False, "confidence": 0.05}] * len(labels)
                train_metrics = None

            result_features = processor.to_result_features(
                gdf_enriched, predictions_all, label_col=label_col
            )
            _persist_best_effort(
                db_session, gdf_enriched, predictions_all,
                model_version=f"catastro_{model_type}_ondemand",
            )
            _persist_verification_best_effort(
                db_session, gdf_enriched, label_col=label_col,
                source_filename=files_data[0][0] if files_data else None,
            )
            n_cherry = sum(1 for p in predictions_all if p["is_cherry"])
            avg_conf = float(np.mean([p["confidence"] for p in predictions_all]))
            gt_arr   = np.array([r.get("ground_truth_cherry", False) for r in result_features])
            pred_arr = np.array([r["is_cherry"] for r in result_features])

            especies = meta.get("especies", {})
            cherry_species = {k: v for k, v in especies.items()
                              if any(kw in k.upper() for kw in CHERRY_KEYWORDS)}
            other_species  = {k: v for k, v in especies.items()
                              if not any(kw in k.upper() for kw in CHERRY_KEYWORDS)}
            area_col = meta.get("area_column")

            result = {
                "status":  "ok",
                "modo":    "enriquecido_catastro",
                "escena_gee": scene_meta,
                "shapefile_info":   info,
                "columna_especie":  label_col,
                "columnas_espectrales_añadidas": cols_added,
                "catastro_stats": {
                    "total_parcelas":          len(gdf_enriched),
                    "parcelas_cerezo_real":    int(meta["n_cherry"]),
                    "parcelas_no_cerezo_real": int(meta["n_no_cherry"]),
                    "superficie_total_ha":     round(float(gdf_enriched[area_col].sum()), 2) if area_col else None,
                    "superficie_cerezo_ha":    round(float(meta["superficie_cherry_ha"]), 2),
                    "especies_cerezo":         cherry_species,
                    "otras_especies":          other_species,
                },
                "metricas_entrenamiento":    train_metrics,
                "accuracy_dataset_completo": round(float((gt_arr == pred_arr).mean()), 4),
                "features_del_modelo":       feature_names,
                "modelo": f"{_MODEL_TYPE_LABELS.get(model_type, model_type)} "
                          "entrenado con features espectrales reales",
                "resumen_prediccion": {
                    "total_geometrias":   len(predictions_all),
                    "cerezos_detectados": n_cherry,
                    "no_cerezos":         len(predictions_all) - n_cherry,
                    "confianza_promedio": round(avg_conf, 4),
                },
                "resultados": result_features,
            }
        else:
            _append_progress("Modo ESPECTRAL (sin columna de especie)")
            model = _get_spectral_rf_model()
            # GEESpectralEnricher ya escribió las columnas con el nombre exacto
            # que el modelo espera (scene_meta["feature_names"]) — no hace falta
            # heurística de detección de alias como en el flujo síncrono.
            features_df = _align_features_to_model(gdf_enriched, model)
            X = features_df.values.astype(np.float32)
            probabilities = model.predict_proba(X)
            predictions = [
                {"is_cherry": bool(p >= 0.5), "confidence": round(float(p), 4)}
                for p in probabilities
            ]
            result_features = processor.to_result_features(gdf_enriched, predictions)
            _persist_best_effort(
                db_session, gdf_enriched, predictions,
                model_version=_model_version_tag(model),
                gee_feature_columns=model.feature_names,
            )
            n_cherry = sum(1 for p in predictions if p["is_cherry"])
            avg_conf = float(np.mean([p["confidence"] for p in predictions]))

            result = {
                "status":  "ok",
                "modo":    "enriquecido_espectral",
                "escena_gee": scene_meta,
                "shapefile_info":   info,
                "columnas_espectrales_añadidas": cols_added,
                "features_usadas": model.feature_names,
                "modelo": f"{_model_label(model)} multitemporal pre-entrenado",
                "aviso_model_type": (
                    f"Pediste '{model_type}' pero el modo espectral siempre clasifica con el "
                    f"modelo actualmente en producción ('{model.model_type}') — no entrena uno "
                    f"nuevo. Para usar '{model_type}' aquí, promuévelo primero desde el Gestor "
                    "de Modelos."
                ) if model.model_type != model_type else None,
                "resumen": {
                    "total_geometrias":   len(predictions),
                    "cerezos_detectados": n_cherry,
                    "no_cerezos":         len(predictions) - n_cherry,
                    "confianza_promedio": round(avg_conf, 4),
                },
                "resultados": result_features,
            }

        _append_progress("✅ Enriquecimiento completado.")
        _set("result", result)
        terminal_status = "done"

    except Exception as exc:
        logger.exception(f"[job {job_id[:8]}] Error en enriquecimiento")
        terminal_error = str(exc)

    finally:
        if db_session is not None:
            try:
                db_session.close()
            except Exception:
                logger.exception(f"[job {job_id[:8]}] Error al cerrar la sesión de DB")
        try:
            shutil.rmtree(job_dir)
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.exception(f"[job {job_id[:8]}] Error al limpiar archivos temporales")
            if terminal_error is None:
                terminal_error = str(exc)
                terminal_status = "error"
        _ENRICH_JOB_SLOTS.release()
        with _JOBS_LOCK:
            job = _ENRICH_JOBS.get(job_id)
            if job is not None:
                job["error"] = terminal_error
                job["status"] = terminal_status

