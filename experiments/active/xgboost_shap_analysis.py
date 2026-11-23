"""Isolated SHAP interpretability analysis for the optimized XGBoost model."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import DATASET, RANDOM_STATE, RESULTS_DIR  # noqa: E402
from src.utils import (  # noqa: E402
    Timer,
    create_directory,
    load_pickle,
    print_header,
    print_info,
    print_success,
    print_warning,
    save_csv,
    save_json,
    save_txt,
)


TARGET_COLUMN = "clase"
EXCLUDED_COLUMNS = {
    TARGET_COLUMN,
    "especie_original",
    "system:index",
    ".geo",
    "geometry",
}
MAX_SAMPLE_SIZE = 2000
TOP_FEATURES_LIMIT = 20
MODEL_PATH = RESULTS_DIR / "experimentos_xgboost" / "xgboost_model.pkl"
VARIABLES_PATH = RESULTS_DIR / "experimentos_xgboost" / "xgboost_variables.pkl"
OUTPUT_DIR = RESULTS_DIR / "experimentos_xgboost" / "shap"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "shap_feature_importance.csv"
SUMMARY_BAR_PATH = OUTPUT_DIR / "shap_summary_bar.png"
SUMMARY_BEESWARM_PATH = OUTPUT_DIR / "shap_summary_beeswarm.png"
TOP_FEATURES_PATH = OUTPUT_DIR / "shap_top_features.json"
REPORT_PATH = OUTPUT_DIR / "shap_report.txt"


def validate_shap() -> Any | None:
    """Validate that SHAP is installed and return the imported module."""

    try:
        import shap
    except ImportError:
        print_warning("Instala SHAP con: pip install shap")
        return None

    return shap


def load_dataset() -> pd.DataFrame:
    """Load the configured dataset from ``config.py``."""

    print_info(f"Cargando dataset desde: {DATASET}")
    dataset = pd.read_csv(DATASET)

    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(
            f"La columna objetivo '{TARGET_COLUMN}' no existe en el dataset."
        )

    return dataset


def load_model_artifacts() -> tuple[Any, list[str]]:
    """Load the trained model and the stored feature order."""

    print_info(f"Cargando modelo desde: {MODEL_PATH}")
    model = load_pickle(MODEL_PATH)

    print_info(f"Cargando variables desde: {VARIABLES_PATH}")
    variables = load_pickle(VARIABLES_PATH)

    if not isinstance(variables, list) or not variables:
        raise ValueError("El archivo xgboost_variables.pkl no contiene una lista valida.")

    return model, variables


def prepare_features(
    dataset: pd.DataFrame,
    feature_order: list[str],
) -> pd.DataFrame:
    """Prepare features using the exact stored order from the trained model."""

    available_columns = set(dataset.columns)
    missing_columns = [column for column in feature_order if column not in available_columns]
    if missing_columns:
        missing_preview = ", ".join(missing_columns[:10])
        raise ValueError(
            "Faltan variables requeridas en el dataset: "
            f"{missing_preview}"
        )

    forbidden_columns = [column for column in feature_order if column in EXCLUDED_COLUMNS]
    if forbidden_columns:
        forbidden_preview = ", ".join(forbidden_columns)
        raise ValueError(
            "Las variables guardadas incluyen columnas excluidas: "
            f"{forbidden_preview}"
        )

    X = dataset.loc[:, feature_order].copy()

    if X.empty:
        raise ValueError("No hay variables disponibles para el analisis SHAP.")

    return X


def sample_features(features: pd.DataFrame) -> pd.DataFrame:
    """Sample up to ``MAX_SAMPLE_SIZE`` rows with reproducible randomness."""

    sample_size = min(len(features), MAX_SAMPLE_SIZE)
    if sample_size == 0:
        raise ValueError("El dataset no contiene registros para analizar.")

    if sample_size == len(features):
        print_info("El dataset tiene <= 2000 registros; se usaran todos.")
        return features.copy()

    print_info(
        f"Aplicando muestra aleatoria reproducible de {sample_size} registros."
    )
    return features.sample(n=sample_size, random_state=RANDOM_STATE).copy()


def extract_positive_class_shap(raw_shap_values: Any) -> Any:
    """Extract SHAP values corresponding to the positive class."""

    if isinstance(raw_shap_values, list):
        if len(raw_shap_values) < 2:
            raise ValueError("No fue posible extraer la clase positiva desde SHAP.")
        return raw_shap_values[1]

    values = getattr(raw_shap_values, "values", raw_shap_values)
    ndim = getattr(values, "ndim", None)

    if ndim == 3:
        return values[:, :, 1]

    if ndim == 2:
        return values

    raise ValueError("Formato de valores SHAP no soportado para clasificacion binaria.")


def build_feature_importance(
    shap_values: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    """Build a ranked feature-importance table from mean absolute SHAP values."""

    importance = pd.Series(abs(shap_values).mean(axis=0), index=feature_names)
    ranked = (
        importance.sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "feature", 0: "mean_abs_shap"})
    )
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked.loc[:, ["feature", "mean_abs_shap", "rank"]]


def save_summary_plots(
    shap_module: Any,
    shap_values: Any,
    features: pd.DataFrame,
) -> None:
    """Generate and save SHAP summary plots."""

    plt.figure(figsize=(12, 10))
    shap_module.summary_plot(
        shap_values,
        features,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()
    plt.savefig(SUMMARY_BAR_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12, 10))
    shap_module.summary_plot(
        shap_values,
        features,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(SUMMARY_BEESWARM_PATH, dpi=300, bbox_inches="tight")
    plt.close()


def build_top_features_payload(importance_df: pd.DataFrame) -> dict[str, Any]:
    """Build the JSON payload containing the top SHAP features."""

    top_features_df = importance_df.head(TOP_FEATURES_LIMIT)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": str(MODEL_PATH),
        "top_features": top_features_df.to_dict(orient="records"),
    }


def build_report(
    records_used: int,
    feature_count: int,
    importance_df: pd.DataFrame,
) -> str:
    """Build a human-readable SHAP report."""

    top_lines = [
        f"{int(row.rank):02d}. {row.feature}: {row.mean_abs_shap:.6f}"
        for row in importance_df.head(TOP_FEATURES_LIMIT).itertuples(index=False)
    ]

    report_lines = [
        "REPORTE SHAP - XGBOOST",
        "",
        f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Modelo analizado: {MODEL_PATH}",
        f"Cantidad de registros usados: {records_used}",
        f"Cantidad de variables: {feature_count}",
        "",
        "Top 20 variables por mean absolute SHAP:",
        *top_lines,
        "",
        "Interpretacion breve:",
        (
            "Mean absolute SHAP resume cuanto cambia, en magnitud promedio, "
            "la prediccion del modelo cuando participa cada variable."
        ),
        (
            "Valores mayores indican variables con influencia mas fuerte en la "
            "salida del modelo, sin distinguir si empujan la prediccion hacia "
            "la clase positiva o negativa."
        ),
        "",
        "Advertencia:",
        "SHAP explica el comportamiento del modelo, no demuestra causalidad.",
    ]
    return "\n".join(report_lines)


def main() -> int:
    """Run the isolated SHAP analysis for the optimized XGBoost model."""

    print_header("XGBOOST SHAP ANALYSIS")
    create_directory(PROJECT_ROOT / "experiments")
    create_directory(OUTPUT_DIR)

    shap_module = validate_shap()
    if shap_module is None:
        return 1

    timer = Timer()

    try:
        model, feature_order = load_model_artifacts()
        dataset = load_dataset()
        features = prepare_features(dataset, feature_order)
        sampled_features = sample_features(features)

        print_info(f"Registros disponibles: {len(features):,}")
        print_info(f"Registros usados para SHAP: {len(sampled_features):,}")
        print_info(f"Variables analizadas: {len(feature_order):,}")

        print_info("Construyendo shap.TreeExplainer(model)...")
        explainer = shap_module.TreeExplainer(model)

        print_info("Calculando valores SHAP para la clase positiva...")
        raw_shap_values = explainer.shap_values(sampled_features)
        positive_shap_values = extract_positive_class_shap(raw_shap_values)

        importance_df = build_feature_importance(positive_shap_values, feature_order)
        top_features_payload = build_top_features_payload(importance_df)
        report_text = build_report(
            records_used=len(sampled_features),
            feature_count=len(feature_order),
            importance_df=importance_df,
        )

        print_info("Generando graficos SHAP...")
        save_summary_plots(
            shap_module=shap_module,
            shap_values=positive_shap_values,
            features=sampled_features,
        )

        print_info("Guardando artefactos SHAP...")
        save_csv(importance_df, FEATURE_IMPORTANCE_PATH, index=False)
        save_json(top_features_payload, TOP_FEATURES_PATH)
        save_txt(report_text, REPORT_PATH)

        elapsed_seconds = timer.stop()

        print_success(f"CSV generado: {FEATURE_IMPORTANCE_PATH}")
        print_success(f"Grafico bar generado: {SUMMARY_BAR_PATH}")
        print_success(f"Grafico beeswarm generado: {SUMMARY_BEESWARM_PATH}")
        print_success(f"JSON generado: {TOP_FEATURES_PATH}")
        print_success(f"Reporte generado: {REPORT_PATH}")
        print_success(f"Analisis SHAP finalizado en {elapsed_seconds:.2f} s")
        return 0

    except Exception as error:
        print_warning(f"El analisis SHAP no pudo completarse: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
