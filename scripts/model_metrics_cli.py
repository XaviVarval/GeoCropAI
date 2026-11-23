#!/usr/bin/env python
"""
CLI de métricas de modelos ML — Detección de Cerezos Satelital.

Ejecutable independiente (no requiere levantar la API ni el dashboard) para
evaluar y comparar los modelos entrenados: accuracy, precision, recall,
F1-Score, ROC-AUC, matriz de confusión e importancia de features. Soporta
cualquier algoritmo registrado en `src.models.registry` (Random Forest,
XGBoost, ...).

Ejemplos:
    # Métricas del modelo de producción actual
    python scripts/model_metrics_cli.py evaluate --target production

    # Métricas de un checkpoint candidato específico
    python scripts/model_metrics_cli.py evaluate --target candidate:20260630_164023_1f167f

    # Métricas de un archivo .pkl arbitrario
    python scripts/model_metrics_cli.py evaluate --target models/checkpoints/mi_modelo.pkl

    # Listar producción + candidatos disponibles
    python scripts/model_metrics_cli.py list

    # Tabla comparativa de todos los candidatos + producción, ordenada por F1
    python scripts/model_metrics_cli.py compare

    # Salida en JSON (para pipelines / CI)
    python scripts/model_metrics_cli.py evaluate --target production --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# Permite ejecutar el script directamente (python scripts/model_metrics_cli.py)
# sin instalar el paquete, agregando la raíz del proyecto al sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# La salida usa UTF-8 (emojis, acentos): en Windows stdout/stderr pueden venir
# en cp1252 (sobre todo cuando se captura por pipe) y un print() reventaría
# con UnicodeEncodeError antes de mostrar nada.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import yaml  # noqa: E402

from src.models.registry import load_model  # noqa: E402
from src.models.train import DEFAULT_DATASET_PATH, evaluate_model  # noqa: E402

CANDIDATES_DIR = Path("models/checkpoints/candidates")
PRODUCTION_MODEL_PATH = Path("models/checkpoints/modelo_cerezo_rf.pkl")
PRODUCTION_SIDECAR_PATH = PRODUCTION_MODEL_PATH.with_suffix(".json")
CONFIG_PATH = "config/model_config.yaml"


# --- Resolución de targets ("production" | "candidate:<id>" | ruta a .pkl) ---

def _resolve_target(target: str) -> tuple[Path, Optional[dict]]:
    """
    Resuelve un `--target` a (ruta_del_pkl, sidecar_json_opcional).

    Acepta:
      - "production"      → modelo actualmente en producción.
      - "candidate:<id>"  → un checkpoint candidato por id.
      - una ruta a un archivo .pkl (busca un .json homónimo como sidecar).
    """
    if target == "production":
        sidecar = (
            json.loads(PRODUCTION_SIDECAR_PATH.read_text(encoding="utf-8"))
            if PRODUCTION_SIDECAR_PATH.exists() else None
        )
        return PRODUCTION_MODEL_PATH, sidecar

    if target.startswith("candidate:"):
        candidate_id = target.split(":", 1)[1]
        pkl_path = CANDIDATES_DIR / f"{candidate_id}.pkl"
        sidecar_path = CANDIDATES_DIR / f"{candidate_id}.json"
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else None
        return pkl_path, sidecar

    path = Path(target)
    sidecar_path = path.with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else None
    return path, sidecar


def evaluate_target(
    target: str,
    dataset_path: str = DEFAULT_DATASET_PATH,
    config_path: str = CONFIG_PATH,
    top_features: int = 15,
) -> dict:
    """Carga un modelo y calcula sus métricas sobre un split de test reproducible."""
    pkl_path, sidecar = _resolve_target(target)
    if not pkl_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {pkl_path}")

    model = load_model(pkl_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if sidecar and "hyperparams" in sidecar:
        test_size = sidecar["hyperparams"].get("test_size", config.get("data", {}).get("test_split", 0.30))
        random_state = sidecar["hyperparams"].get("random_state", 42)
        split_origin = "hiperparámetros del checkpoint (sidecar .json)"
    else:
        test_size = config.get("data", {}).get("test_split", 0.30)
        random_state = config.get("models", {}).get(model.model_type, {}).get("random_state", 42)
        split_origin = (
            "valores por defecto de config/model_config.yaml "
            "(sin sidecar .json — el split podría no coincidir exactamente con el de entrenamiento)"
        )

    eval_result = evaluate_model(model, test_size=test_size, random_state=random_state, dataset_path=dataset_path)
    metrics = eval_result["metrics"]
    importances = model.get_feature_importances()
    top = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:top_features]

    return {
        "target": target,
        "model_type": model.model_type,
        "model_path": str(pkl_path),
        "split_origin": split_origin,
        "test_size": test_size,
        "random_state": random_state,
        "n_test_samples": eval_result["n_test_samples"],
        "validation": eval_result["validation"],
        "n_features": len(model.feature_names or []),
        "trained_at": model.trained_at,
        # Modelos legacy no serializan hyperparams en el .pkl — se cae al
        # sidecar .json del checkpoint si existe.
        "hyperparams": dict(model.hyperparams or {}) or (sidecar or {}).get("hyperparams", {}),
        "metrics": metrics,
        "top_features": [{"feature": f, "importance": round(v, 4)} for f, v in top],
    }


# --- Salida por consola ---

def _print_table(headers: list[str], rows: list[list]) -> None:
    str_rows = [[str(c) for c in row] for row in rows]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in str_rows)) if str_rows else len(headers[i])
        for i in range(len(headers))
    ]

    def fmt_row(cells: list[str]) -> str:
        return " | ".join(c.ljust(w) for c, w in zip(cells, widths))

    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for row in str_rows:
        print(fmt_row(row))


def cmd_evaluate(args: argparse.Namespace) -> None:
    result = evaluate_target(args.target, args.dataset, args.config, args.top_features)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    m = result["metrics"]
    print(f"\n=== Métricas del modelo: {args.target} ===")
    print(f"Algoritmo:        {result['model_type']}")
    print(f"Archivo:          {result['model_path']}")
    print(f"Split de test:    {result['test_size']:.0%} (random_state={result['random_state']}) — {result['split_origin']}")
    print(f"Muestras de evaluación: {result['n_test_samples']}")
    print(f"Advertencia: {result['validation']['warning']}\n")

    _print_table(
        ["Métrica", "Valor"],
        [
            ["Accuracy", f"{m['accuracy']:.4f}"],
            ["Precision", f"{m['precision']:.4f}"],
            ["Recall", f"{m['recall']:.4f}"],
            ["F1-Score", f"{m['f1_score']:.4f}"],
            ["ROC-AUC", f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"],
        ],
    )

    cm = m.get("confusion_matrix")
    if cm:
        print("\nMatriz de confusión (filas=real, columnas=predicho):")
        _print_table(
            ["", "Pred. No-Cerezo", "Pred. Cerezo"],
            [
                ["Real No-Cerezo", cm[0][0], cm[0][1]],
                ["Real Cerezo", cm[1][0], cm[1][1]],
            ],
        )

    if result["top_features"]:
        print(f"\nTop {len(result['top_features'])} features más importantes:")
        _print_table(
            ["Feature", "Importancia"],
            [[tf["feature"], f"{tf['importance']:.4f}"] for tf in result["top_features"]],
        )

    if args.report:
        print("\nReporte de clasificación (scikit-learn):")
        print(m.get("classification_report", "N/A"))


def cmd_list(args: argparse.Namespace) -> None:
    filas: list[dict] = []
    if PRODUCTION_MODEL_PATH.exists():
        prod_type = "?"
        if PRODUCTION_SIDECAR_PATH.exists():
            prod_type = json.loads(PRODUCTION_SIDECAR_PATH.read_text(encoding="utf-8")).get("model_type", "?")
        filas.append({"target": "production", "model_type": prod_type, "estado": "en uso"})

    if CANDIDATES_DIR.exists():
        for sidecar_path in sorted(CANDIDATES_DIR.glob("*.json"), reverse=True):
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            filas.append({
                "target": f"candidate:{data['candidate_id']}",
                "model_type": data.get("model_type", "random_forest"),
                "estado": "promovido" if data.get("promoted") else "",
                "nombre": data.get("nombre"),
                "created_at": data.get("created_at"),
            })

    if getattr(args, "json", False):
        print(json.dumps(filas, indent=2, ensure_ascii=False))
        return

    if not filas:
        print("No hay modelos entrenados todavía (ni producción ni candidatos).")
        return

    _ESTADOS = {"en uso": "✅ en uso", "promovido": "✅ promovido"}
    _print_table(
        ["Target", "Algoritmo", "Estado"],
        [[f["target"], f["model_type"], _ESTADOS.get(f["estado"], "")] for f in filas],
    )


def cmd_compare(args: argparse.Namespace) -> None:
    targets = ["production"] if PRODUCTION_MODEL_PATH.exists() else []
    if CANDIDATES_DIR.exists():
        targets += [f"candidate:{p.stem}" for p in sorted(CANDIDATES_DIR.glob("*.json"))]

    if not targets:
        print("No hay modelos entrenados todavía (ni producción ni candidatos).")
        return

    results = []
    for target in targets:
        try:
            results.append(evaluate_target(target, args.dataset, args.config, top_features=1))
        except Exception as exc:
            print(f"⚠️  No se pudo evaluar '{target}': {exc}", file=sys.stderr)

    if not results:
        print("Ningún modelo pudo evaluarse correctamente.")
        return

    results.sort(key=lambda r: r["metrics"]["f1_score"], reverse=True)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    rows = [
        [
            r["target"],
            r["model_type"],
            f"{r['metrics']['accuracy']:.4f}",
            f"{r['metrics']['precision']:.4f}",
            f"{r['metrics']['recall']:.4f}",
            f"{r['metrics']['f1_score']:.4f}",
            f"{r['metrics']['roc_auc']:.4f}" if r["metrics"].get("roc_auc") is not None else "N/A",
        ]
        for r in results
    ]
    print("\n=== Comparación de modelos (ordenado por F1-Score, mejor primero) ===\n")
    _print_table(["Target", "Algoritmo", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model_metrics_cli",
        description="Métricas de los modelos ML de detección de cerezos, vía consola.",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH, help="CSV de features (default: dataset Fase 0)")
    parser.add_argument("--config", default=CONFIG_PATH, help="Ruta a config/model_config.yaml")

    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Métricas detalladas de un modelo específico")
    p_eval.add_argument(
        "--target", required=True,
        help="'production' | 'candidate:<id>' | ruta a un archivo .pkl",
    )
    p_eval.add_argument("--top-features", type=int, default=15, help="Cuántas features mostrar (default: 15)")
    p_eval.add_argument("--report", action="store_true", help="Incluir classification_report completo de scikit-learn")
    p_eval.add_argument("--json", action="store_true", help="Salida en JSON en vez de tablas")
    p_eval.set_defaults(func=cmd_evaluate)

    p_list = sub.add_parser("list", help="Listar producción + checkpoints candidatos disponibles")
    p_list.add_argument("--json", action="store_true", help="Salida en JSON en vez de tabla")
    p_list.set_defaults(func=cmd_list)

    p_cmp = sub.add_parser("compare", help="Comparar producción + todos los candidatos (ranking por F1-Score)")
    p_cmp.add_argument("--json", action="store_true", help="Salida en JSON (detalle completo) en vez de la tabla")
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
