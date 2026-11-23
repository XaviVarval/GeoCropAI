"""
Compatibilidad hacia atrás.

El modelo Random Forest vive ahora en
`src.models.random_forest_model.RandomForestCherryModel` (parte de la capa
de abstracción multi-algoritmo en `src/models/base.py` + `registry.py`).
Este módulo se mantiene para no romper código/tests existentes que
importen `from src.models.baseline_rf import CherryRandomForest`, y para
alojar el generador de datos sintéticos usado en tests y demos rápidas.
"""

from __future__ import annotations

import numpy as np

from src.models.random_forest_model import RandomForestCherryModel as CherryRandomForest

__all__ = ["CherryRandomForest", "generate_synthetic_training_data"]


def generate_synthetic_training_data(
    n_samples: int = 1000, n_features: int = 13, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Genera datos sintéticos para demostración del pipeline.

    Los datos simulan patrones espectrales típicos de cerezos vs otros cultivos.

    Args:
        n_samples: Número de muestras
        n_features: Número de features
        random_state: Semilla

    Returns:
        Tupla (X, y, feature_names)
    """
    rng = np.random.default_rng(random_state)

    feature_names = [
        "NDVI_mean", "NDVI_std", "NDRE_mean", "NDRE_std",
        "SAVI_mean", "EVI_mean", "GNDVI_mean",
        "B02_mean", "B03_mean", "B04_mean", "B05_mean", "B08_mean", "B11_mean",
    ]

    n_cherry = n_samples // 2
    n_other = n_samples - n_cherry

    # Cerezos: NDVI alto (0.6-0.85), NDRE moderado-alto
    cherry_features = np.column_stack([
        rng.uniform(0.6, 0.85, n_cherry),      # NDVI_mean
        rng.uniform(0.05, 0.15, n_cherry),     # NDVI_std
        rng.uniform(0.3, 0.55, n_cherry),      # NDRE_mean
        rng.uniform(0.03, 0.10, n_cherry),     # NDRE_std
        rng.uniform(0.4, 0.7, n_cherry),       # SAVI_mean
        rng.uniform(0.35, 0.65, n_cherry),     # EVI_mean
        rng.uniform(0.5, 0.75, n_cherry),      # GNDVI_mean
        rng.uniform(0.02, 0.05, n_cherry),     # B02_mean
        rng.uniform(0.04, 0.08, n_cherry),     # B03_mean
        rng.uniform(0.02, 0.06, n_cherry),     # B04_mean
        rng.uniform(0.05, 0.12, n_cherry),     # B05_mean
        rng.uniform(0.25, 0.45, n_cherry),     # B08_mean
        rng.uniform(0.08, 0.15, n_cherry),     # B11_mean
    ])

    # Otros cultivos: NDVI variable, diferentes patrones
    other_features = np.column_stack([
        rng.uniform(0.2, 0.7, n_other),        # NDVI_mean
        rng.uniform(0.05, 0.25, n_other),      # NDVI_std
        rng.uniform(0.1, 0.4, n_other),        # NDRE_mean
        rng.uniform(0.03, 0.15, n_other),      # NDRE_std
        rng.uniform(0.15, 0.55, n_other),      # SAVI_mean
        rng.uniform(0.1, 0.5, n_other),        # EVI_mean
        rng.uniform(0.2, 0.6, n_other),        # GNDVI_mean
        rng.uniform(0.03, 0.08, n_other),      # B02_mean
        rng.uniform(0.04, 0.10, n_other),      # B03_mean
        rng.uniform(0.03, 0.10, n_other),      # B04_mean
        rng.uniform(0.04, 0.15, n_other),      # B05_mean
        rng.uniform(0.10, 0.35, n_other),      # B08_mean
        rng.uniform(0.10, 0.25, n_other),      # B11_mean
    ])

    X = np.vstack([cherry_features, other_features])
    y = np.concatenate([np.ones(n_cherry), np.zeros(n_other)])

    # Shuffle
    shuffle_idx = rng.permutation(n_samples)
    X = X[shuffle_idx]
    y = y[shuffle_idx]

    return X, y, feature_names


if __name__ == "__main__":
    # Demo: entrenar con datos sintéticos
    X, y, feature_names = generate_synthetic_training_data(n_samples=1000)

    # Split
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Entrenar
    model = CherryRandomForest()
    model.train(X_train, y_train, feature_names=feature_names)

    # Evaluar
    metrics = model.evaluate(X_test, y_test)

    # Guardar
    model.save("models/baseline_rf.pkl")
    print(f"\nModelo baseline entrenado. F1-Score: {metrics['f1_score']:.4f}")
