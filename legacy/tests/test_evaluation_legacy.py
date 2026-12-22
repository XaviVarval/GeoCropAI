# ==========================================================
# TEST_EVALUATION.PY
# GeoCropAI Framework
# Prueba unitaria legacy de evaluation.py
# ==========================================================

from GeoCropAI.src.dataset import load_dataset
from src.trainer import run_training
from legacy.training.evaluation import run_evaluation


print("=" * 60)
print("TEST UNITARIO - EVALUATION")
print("=" * 60)

# ==========================================================
# DATASET
# ==========================================================

X_train, X_test, y_train, y_test, variables, _ = load_dataset()

# ==========================================================
# ENTRENAMIENTO
# ==========================================================

modelo, importancia, variables = run_training(
    X_train,
    y_train,
    variables
)

# ==========================================================
# EVALUACION
# ==========================================================

resultados = run_evaluation(
    modelo,
    X_test,
    y_test
)

# ==========================================================
# VALIDACIONES
# ==========================================================

print("\n")
print("=" * 60)
print("VALIDACIONES")
print("=" * 60)

assert "accuracy" in resultados
assert "precision" in resultados
assert "recall" in resultados
assert "f1" in resultados
assert "auc" in resultados
assert "probabilities" in resultados
assert "matrix" in resultados

print("Accuracy")
print("Precision")
print("Recall")
print("F1")
print("AUC")
print("Probabilidades")
print("Matriz de confusion")

print("\n")
print("=" * 60)
print("TEST SUPERADO")
print("=" * 60)
