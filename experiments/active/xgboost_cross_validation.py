"""Cross-validation stability analysis for the isolated XGBoost experiment."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import DATASET, RANDOM_STATE, RESULTS_DIR  # noqa: E402
from src.evaluation_engine import (  # noqa: E402
    calculate_classification_metrics,
    calculate_confusion_matrix,
    generate_metrics_report,
)
from src.utils import (  # noqa: E402
    Timer,
    create_directory,
    load_json,
    print_header,
    print_info,
    print_success,
    print_warning,
    save_csv,
    save_json,
    save_txt,
)


TARGET_COLUMN = "clase"
DEFAULT_THRESHOLD = 0.33
EXCLUDED_COLUMNS = {
    TARGET_COLUMN,
    "especie_original",
    "system:index",
    ".geo",
    "geometry",
}
EXPERIMENT_OUTPUT_DIR = RESULTS_DIR / "experimentos_xgboost"
BEST_PARAMS_PATH = EXPERIMENT_OUTPUT_DIR / "xgboost_best_params.json"
CV_OUTPUT_DIR = EXPERIMENT_OUTPUT_DIR / "cross_validation"
CV_RESULTS_PATH = CV_OUTPUT_DIR / "xgboost_cv_results.csv"
CV_SUMMARY_PATH = CV_OUTPUT_DIR / "xgboost_cv_summary.json"
CV_REPORT_PATH = CV_OUTPUT_DIR / "xgboost_cv_report.txt"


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


def load_best_params() -> dict[str, Any]:
    """Load tuned XGBoost hyperparameters from the experiment outputs."""

    if not BEST_PARAMS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el archivo de mejores parametros: {BEST_PARAMS_PATH}"
        )

    print_info(f"Cargando mejores parametros desde: {BEST_PARAMS_PATH}")
    parameters = load_json(BEST_PARAMS_PATH)

    if not isinstance(parameters, dict):
        raise ValueError("El archivo de mejores parametros no contiene un diccionario.")

    return parameters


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


def evaluate_fold(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate a single cross-validation fold."""

    y_proba = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
    y_pred = (y_proba >= threshold).astype(int)

    metrics = calculate_classification_metrics(y_test, y_pred, y_proba)
    confusion_df = calculate_confusion_matrix(y_test, y_pred)

    return {
        "metrics": metrics,
        "confusion_df": confusion_df,
    }


def build_cv_report(
    results_df: pd.DataFrame,
    summary: dict[str, Any],
    best_fold_metrics: dict[str, Any] | None,
) -> str:
    """Build a plain-text cross-validation report."""

    report_lines = [
        "=" * 60,
        "GEOCROPAI XGBOOST CROSS-VALIDATION REPORT",
        "=" * 60,
        f"Total folds: {summary['n_folds']}",
        f"Threshold: {summary['threshold']}",
        f"Dataset: {summary['dataset_file']}",
        "",
        "Summary Metrics",
        "-" * 60,
        f"Accuracy Mean : {summary['accuracy_mean']}",
        f"Accuracy Std  : {summary['accuracy_std']}",
        f"Precision Mean: {summary['precision_mean']}",
        f"Precision Std : {summary['precision_std']}",
        f"Recall Mean   : {summary['recall_mean']}",
        f"Recall Std    : {summary['recall_std']}",
        f"F1 Mean       : {summary['f1_mean']}",
        f"F1 Std        : {summary['f1_std']}",
        f"ROC AUC Mean  : {summary['roc_auc_mean']}",
        f"ROC AUC Std   : {summary['roc_auc_std']}",
        f"PR AUC Mean   : {summary['pr_auc_mean']}",
        f"PR AUC Std    : {summary['pr_auc_std']}",
        "",
        "Fold Results",
        "-" * 60,
        results_df.to_string(index=False),
    ]

    if best_fold_metrics is not None:
        report_lines.extend(
            [
                "",
                "Best Fold Metrics",
                "-" * 60,
                generate_metrics_report(best_fold_metrics),
            ]
        )

    return "\n".join(report_lines)


def main() -> int:
    """Run XGBoost cross-validation using tuned hyperparameters."""

    print_header("XGBOOST CROSS VALIDATION")
    create_directory(CV_OUTPUT_DIR)

    classifier_class = validate_xgboost()
    if classifier_class is None:
        return 1

    timer = Timer()

    try:
        dataset = load_dataset()
        best_params = load_best_params()
        X, y, feature_names = prepare_features(dataset)

        print_info(f"Muestras totales: {len(dataset):,}")
        print_info(f"Variables predictoras: {len(feature_names):,}")
        print_info(f"Threshold fijo para CV: {DEFAULT_THRESHOLD:.2f}")

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        results: list[dict[str, Any]] = []
        best_fold_metrics: dict[str, Any] | None = None
        best_fold_f1 = float("-inf")

        for fold_index, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
            print_info(f"Entrenando fold {fold_index}/5...")

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model = classifier_class(**best_params)
            model.fit(X_train, y_train)

            evaluation = evaluate_fold(
                model=model,
                X_test=X_test,
                y_test=y_test,
                threshold=DEFAULT_THRESHOLD,
            )
            metrics = evaluation["metrics"]

            row = {
                "fold": fold_index,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
            }
            results.append(row)

            current_f1 = float(metrics.get("f1") or 0.0)
            if current_f1 > best_fold_f1:
                best_fold_f1 = current_f1
                best_fold_metrics = metrics

        results_df = pd.DataFrame(results)
        metric_columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]

        summary = {
            "dataset_file": str(DATASET),
            "best_params_file": str(BEST_PARAMS_PATH),
            "threshold": DEFAULT_THRESHOLD,
            "n_folds": 5,
            "n_samples": int(len(dataset)),
            "n_features": int(len(feature_names)),
            "best_params": best_params,
        }

        for metric in metric_columns:
            summary[f"{metric}_mean"] = float(results_df[metric].mean())
            summary[f"{metric}_std"] = float(results_df[metric].std(ddof=0))

        report_text = build_cv_report(
            results_df=results_df,
            summary=summary,
            best_fold_metrics=best_fold_metrics,
        )

        save_csv(results_df, CV_RESULTS_PATH, index=False)
        save_json(summary, CV_SUMMARY_PATH)
        save_txt(report_text, CV_REPORT_PATH)

        elapsed_seconds = timer.stop()

        print_info(f"Accuracy promedio: {summary['accuracy_mean']:.4f}")
        print_info(f"Precision promedio: {summary['precision_mean']:.4f}")
        print_info(f"Recall promedio: {summary['recall_mean']:.4f}")
        print_info(f"F1 promedio: {summary['f1_mean']:.4f}")
        print_info(f"ROC AUC promedio: {summary['roc_auc_mean']:.4f}")
        print_info(f"PR AUC promedio: {summary['pr_auc_mean']:.4f}")
        print_success(f"Resultados CV guardados en: {CV_RESULTS_PATH}")
        print_success(f"Resumen CV guardado en: {CV_SUMMARY_PATH}")
        print_success(f"Reporte CV guardado en: {CV_REPORT_PATH}")
        print_success(
            f"Cross-validation XGBoost finalizada en {elapsed_seconds:.2f} s"
        )
        return 0

    except Exception as error:
        print_warning(f"La validacion cruzada de XGBoost no pudo completarse: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
