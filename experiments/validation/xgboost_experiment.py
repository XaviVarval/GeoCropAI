"""Isolated XGBoost experiment for the GeoCropAI framework."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import DATASET, RANDOM_STATE, RESULTS_DIR, TEST_SIZE  # noqa: E402
from src.evaluation_engine import (  # noqa: E402
    calculate_classification_metrics,
    calculate_confusion_matrix,
    calculate_feature_importance,
    generate_metrics_report,
    save_metrics_outputs,
)
from src.utils import (  # noqa: E402
    Timer,
    create_directory,
    print_header,
    print_info,
    print_success,
    print_warning,
    save_csv,
    save_json,
    save_pickle,
)


TARGET_COLUMN = "clase"
DEFAULT_THRESHOLD = 0.50
ENABLE_XGB_TUNING = True
EXCLUDED_COLUMNS = {
    TARGET_COLUMN,
    "especie_original",
    "system:index",
    ".geo",
    "geometry",
}
OUTPUT_DIR = RESULTS_DIR / "experimentos_xgboost"
MODEL_PATH = OUTPUT_DIR / "xgboost_model_Sector_2.pkl"
VARIABLES_PATH = OUTPUT_DIR / "xgboost_variables_Sector_2.pkl"
THRESHOLD_PATH = OUTPUT_DIR / "xgboost_threshold_Sector_2.pkl"
THRESHOLD_METRICS_PATH = OUTPUT_DIR / "xgboost_threshold_metrics_Sector_2.csv"
REPORT_THRESHOLD_050_PATH = OUTPUT_DIR / "xgboost_report_threshold_050_Sector_2.txt"
REPORT_THRESHOLD_OPTIMAL_PATH = OUTPUT_DIR / "xgboost_report_threshold_optimal_Sector_2.txt"
BEST_PARAMS_PATH = OUTPUT_DIR / "xgboost_best_params_Sector_2.json"
TUNING_RESULTS_PATH = OUTPUT_DIR / "xgboost_tuning_results_Sector_2.csv"
EXPECTED_OUTPUT_NAMES = {
    "metrics_csv": OUTPUT_DIR / "xgboost_metrics_Sector_2.csv",
    "metrics_json": OUTPUT_DIR / "xgboost_metrics_Sector_2.json",
    "report_txt": OUTPUT_DIR / "xgboost_report_Sector_2.txt",
    "confusion_matrix_csv": OUTPUT_DIR / "xgboost_confusion_matrix_Sector_2.csv",
    "feature_importance_csv": OUTPUT_DIR / "xgboost_feature_importance_Sector_2.csv",
}
XGB_PARAMETERS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "eval_metric": "logloss",
}
XGB_PARAM_DISTRIBUTIONS = {
    "n_estimators": [300, 500, 700, 1000],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "gamma": [0, 0.1, 0.2, 0.5],
    "reg_alpha": [0, 0.01, 0.1, 1],
    "reg_lambda": [1, 1.5, 2, 3],
}


def validate_xgboost() -> type[Any] | None:
    """Validate that XGBoost is installed and return the classifier class."""

    try:
        from xgboost import XGBClassifier
    except ImportError:
        print_warning("Instala XGBoost con: pip install xgboost")
        return None

    return XGBClassifier


def load_dataset() -> pd.DataFrame:
    """Load the configured dataset and validate the target column."""

    print_info(f"Cargando dataset desde: {DATASET}")
    dataset = pd.read_csv(DATASET)

    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(
            f"La columna objetivo '{TARGET_COLUMN}' no existe en el dataset."
        )

    return dataset


def prepare_features(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Prepare feature matrix, target vector, and selected feature names."""

    feature_columns = [
        column
        for column in dataset.columns
        if column not in EXCLUDED_COLUMNS
    ]

    if not feature_columns:
        raise ValueError(
            "No se encontraron variables predictoras luego de excluir columnas."
        )

    X = dataset[feature_columns].copy()
    y = dataset[TARGET_COLUMN].copy()

    return X, y, feature_columns


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the dataset into training and testing subsets."""

    print_info("Separando train/test...")
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    classifier_class: type[Any],
    parameters: dict[str, Any],
) -> Any:
    """Train an XGBoost classifier with predefined parameters."""

    print_info("Entrenando modelo XGBoost...")
    model = classifier_class(**parameters)
    model.fit(X_train, y_train)
    return model


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    classifier_class: type[Any],
) -> tuple[dict[str, Any], float, pd.DataFrame]:
    """Tune XGBoost hyperparameters with randomized search."""

    print_info("Iniciando tuning de hiperparametros para XGBoost...")

    base_model = classifier_class(**XGB_PARAMETERS)
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=XGB_PARAM_DISTRIBUTIONS,
        n_iter=30,
        scoring="f1",
        n_jobs=-1,
        cv=cv,
        verbose=1,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)

    tuning_results_df = pd.DataFrame(search.cv_results_).sort_values(
        by="rank_test_score"
    ).reset_index(drop=True)

    best_params = {
        **XGB_PARAMETERS,
        **search.best_params_,
    }
    best_score = float(search.best_score_)

    return best_params, best_score, tuning_results_df


def evaluate_threshold(
    y_true: pd.Series,
    y_proba: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate classification outputs for a specific probability threshold."""

    y_pred = (y_proba >= threshold).astype(int)
    metrics = calculate_classification_metrics(y_true, y_pred, y_proba)
    confusion_df = calculate_confusion_matrix(y_true, y_pred)

    true_negative = int(confusion_df.iloc[0, 0])
    false_positive = int(confusion_df.iloc[0, 1])
    false_negative = int(confusion_df.iloc[1, 0])
    true_positive = int(confusion_df.iloc[1, 1])

    specificity_denominator = true_negative + false_positive
    sensitivity_denominator = true_positive + false_negative

    metrics.update(
        {
            "threshold": float(threshold),
            "specificity": (
                true_negative / specificity_denominator
                if specificity_denominator > 0
                else 0.0
            ),
            "sensitivity": (
                true_positive / sensitivity_denominator
                if sensitivity_denominator > 0
                else 0.0
            ),
        }
    )

    return {
        "metrics": metrics,
        "confusion_df": confusion_df,
        "y_pred": y_pred,
    }


def optimize_threshold(
    y_true: pd.Series,
    y_proba: pd.Series,
    threshold_min: float = 0.0,
    threshold_max: float = 1.0,
    step: float = 0.01,
) -> tuple[float, pd.DataFrame, dict[str, Any]]:
    """Search for the threshold that maximizes F1 score."""

    rows: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    best_threshold = threshold_min

    threshold = threshold_min
    while threshold <= threshold_max + 1e-9:
        rounded_threshold = round(threshold, 2)
        result = evaluate_threshold(y_true, y_proba, rounded_threshold)
        metrics = result["metrics"]

        rows.append(
            {
                "threshold": rounded_threshold,
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "specificity": metrics.get("specificity"),
                "sensitivity": metrics.get("sensitivity"),
                "true_negative": metrics.get("true_negative"),
                "false_positive": metrics.get("false_positive"),
                "false_negative": metrics.get("false_negative"),
                "true_positive": metrics.get("true_positive"),
            }
        )

        if best_result is None:
            best_result = result
            best_threshold = rounded_threshold
        else:
            current_f1 = metrics.get("f1") or 0.0
            best_f1 = best_result["metrics"].get("f1") or 0.0

            if current_f1 > best_f1 or (
                current_f1 == best_f1 and rounded_threshold < best_threshold
            ):
                best_result = result
                best_threshold = rounded_threshold

        threshold += step

    threshold_metrics_df = pd.DataFrame(rows)
    threshold_metrics_df = threshold_metrics_df.sort_values(
        by="threshold"
    ).reset_index(drop=True)

    if best_result is None:
        raise ValueError("No se pudo optimizar el threshold.")

    return best_threshold, threshold_metrics_df, best_result


def rename_exported_outputs(saved_paths: dict[str, Path]) -> dict[str, Path]:
    """Rename exported outputs to the required filenames."""

    rename_map = {
        "metrics_csv": EXPECTED_OUTPUT_NAMES["metrics_csv"],
        "metrics_json": EXPECTED_OUTPUT_NAMES["metrics_json"],
        "report_txt": EXPECTED_OUTPUT_NAMES["report_txt"],
        "confusion_matrix_csv": EXPECTED_OUTPUT_NAMES["confusion_matrix_csv"],
        "feature_importance_csv": EXPECTED_OUTPUT_NAMES["feature_importance_csv"],
    }

    final_paths: dict[str, Path] = {}

    for key, target_path in rename_map.items():
        source_path = saved_paths.get(key)

        if source_path is None:
            continue

        if source_path != target_path:
            source_path.replace(target_path)

        final_paths[key] = target_path

    return final_paths


def print_metrics_summary(title: str, metrics: dict[str, Any]) -> None:
    """Print a compact metrics summary for the console."""

    print_info(title)
    print_info(f"Threshold: {metrics.get('threshold')}")
    print_info(f"Accuracy: {metrics.get('accuracy')}")
    print_info(f"Precision: {metrics.get('precision')}")
    print_info(f"Recall: {metrics.get('recall')}")
    print_info(f"F1: {metrics.get('f1')}")
    print_info(f"Specificity: {metrics.get('specificity')}")
    print_info(f"Sensitivity: {metrics.get('sensitivity')}")
    print_info(f"ROC AUC: {metrics.get('roc_auc')}")
    print_info(f"PR AUC: {metrics.get('pr_auc')}")


def main() -> int:
    """Run the isolated XGBoost experiment."""

    print_header("XGBOOST EXPERIMENT")
    create_directory(PROJECT_ROOT / "experiments")
    create_directory(OUTPUT_DIR)

    classifier_class = validate_xgboost()
    if classifier_class is None:
        return 1

    timer = Timer()

    try:
        dataset = load_dataset()
        X, y, feature_names = prepare_features(dataset)
        X_train, X_test, y_train, y_test = split_dataset(X, y)

        print_info(f"Muestras totales: {len(dataset):,}")
        print_info(f"Variables predictoras: {len(feature_names):,}")
        print_info(f"Muestras train: {len(X_train):,}")
        print_info(f"Muestras test: {len(X_test):,}")

        final_parameters = dict(XGB_PARAMETERS)

        if ENABLE_XGB_TUNING:
            tuned_parameters, best_cv_score, tuning_results_df = tune_xgboost(
                X_train,
                y_train,
                classifier_class,
            )
            final_parameters = tuned_parameters
            save_json(final_parameters, BEST_PARAMS_PATH)
            save_csv(tuning_results_df, TUNING_RESULTS_PATH, index=False)
            print_info(f"Mejores hiperparametros: {final_parameters}")
            print_info(f"Mejor score CV (f1): {best_cv_score:.4f}")
            print_success(f"Best params guardados en: {BEST_PARAMS_PATH}")
            print_success(
                f"Resultados de tuning exportados en: {TUNING_RESULTS_PATH}"
            )
        else:
            print_info("Tuning deshabilitado. Se usaran parametros base de XGBoost.")

        model = train_xgboost(
            X_train,
            y_train,
            classifier_class,
            final_parameters,
        )

        print_info("Generando probabilidades...")
        y_proba = pd.Series(
            model.predict_proba(X_test)[:, 1],
            index=y_test.index,
        )

        print_info("Evaluando threshold fijo 0.50...")
        fixed_result = evaluate_threshold(y_test, y_proba, DEFAULT_THRESHOLD)
        fixed_metrics = fixed_result["metrics"]
        fixed_confusion_df = fixed_result["confusion_df"]

        print_info("Optimizando threshold...")
        optimal_threshold, threshold_metrics_df, optimal_result = optimize_threshold(
            y_test,
            y_proba,
        )
        optimal_metrics = optimal_result["metrics"]
        optimal_confusion_df = optimal_result["confusion_df"]

        feature_importance_df = calculate_feature_importance(
            feature_names=feature_names,
            feature_importances=model.feature_importances_,
        )

        report_threshold_050 = generate_metrics_report(
            metrics=fixed_metrics,
            confusion_df=fixed_confusion_df,
            feature_importance_df=feature_importance_df,
        )
        report_threshold_optimal = generate_metrics_report(
            metrics=optimal_metrics,
            confusion_df=optimal_confusion_df,
            feature_importance_df=feature_importance_df,
        )

        print_info("Guardando artefactos del experimento...")
        save_pickle(model, MODEL_PATH)
        save_pickle(feature_names, VARIABLES_PATH)
        save_pickle(optimal_threshold, THRESHOLD_PATH)
        save_csv(threshold_metrics_df, THRESHOLD_METRICS_PATH, index=False)

        saved_paths = save_metrics_outputs(
            metrics=optimal_metrics,
            confusion_df=optimal_confusion_df,
            output_dir=OUTPUT_DIR,
            feature_importance_df=feature_importance_df,
            report_text=report_threshold_optimal,
            file_prefix="xgboost",
        )
        final_paths = rename_exported_outputs(saved_paths)
        EXPECTED_OUTPUT_NAMES["report_txt"].write_text(
            report_threshold_optimal,
            encoding="utf-8",
        )
        REPORT_THRESHOLD_050_PATH.write_text(report_threshold_050, encoding="utf-8")
        REPORT_THRESHOLD_OPTIMAL_PATH.write_text(
            report_threshold_optimal,
            encoding="utf-8",
        )

        elapsed_seconds = timer.stop()

        print_metrics_summary("Metricas con threshold 0.50", fixed_metrics)
        print_info(f"Mejor threshold encontrado: {optimal_threshold:.2f}")
        print_metrics_summary("Metricas con threshold optimo", optimal_metrics)
        print_info(
            f"Cambio en F1: "
            f"{(optimal_metrics.get('f1') or 0.0) - (fixed_metrics.get('f1') or 0.0):+.4f}"
        )
        print_info(
            f"Cambio en Recall: "
            f"{(optimal_metrics.get('recall') or 0.0) - (fixed_metrics.get('recall') or 0.0):+.4f}"
        )
        print_info(
            f"Cambio en Precision: "
            f"{(optimal_metrics.get('precision') or 0.0) - (fixed_metrics.get('precision') or 0.0):+.4f}"
        )

        print_success(f"Modelo guardado en: {MODEL_PATH}")
        print_success(f"Variables guardadas en: {VARIABLES_PATH}")
        print_success(f"Threshold optimo guardado en: {THRESHOLD_PATH}")
        print_success(
            f"Metricas de threshold exportadas en: {THRESHOLD_METRICS_PATH}"
        )
        for path in final_paths.values():
            print_success(f"Salida generada: {path}")
        print_success(f"Reporte threshold 0.50: {REPORT_THRESHOLD_050_PATH}")
        print_success(f"Reporte threshold optimo: {REPORT_THRESHOLD_OPTIMAL_PATH}")
        print_success(f"Experimento XGBoost finalizado en {elapsed_seconds:.2f} s")
        return 0

    except Exception as error:
        print_warning(f"El experimento XGBoost no pudo completarse: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
