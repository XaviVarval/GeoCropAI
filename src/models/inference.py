"""
Pipeline de inferencia para detección de cerezos.

Carga el modelo multitemporal entrenado (Random Forest, XGBoost, ...) y
ejecuta predicciones georreferenciadas sobre nuevas parcelas.
"""

import numpy as np
from pathlib import Path
from typing import Optional

from loguru import logger


class CherryInferencePipeline:
    """
    Pipeline de inferencia para detección de plantaciones de cerezos.

    Agnóstico al algoritmo: carga cualquier modelo serializado con
    `BaseCherryModel.save()` (Random Forest, XGBoost, ...) vía
    `src.models.registry.load_model`.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.39,
    ):
        """
        Args:
            model_path: ruta al modelo serializado (`BaseCherryModel.save()`).
            confidence_threshold: umbral de confianza para clasificación.
        """
        self.confidence_threshold = confidence_threshold
        self.model = None

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str | Path):
        """Carga el modelo (cualquier algoritmo registrado) desde archivo."""
        from src.models.registry import load_model

        self.model = load_model(Path(model_path))
        logger.info(f"Modelo ({self.model.model_type}) cargado desde {model_path}")

    def predict_parcela(self, features: np.ndarray) -> dict:
        """
        Predice si una parcela es de cerezos.

        Args:
            features: vector de features espectrales, en el mismo orden que
                ``self.model.feature_names``.

        Returns:
            Diccionario con predicción y confianza.
        """
        if self.model is None:
            raise RuntimeError("No hay modelo cargado. Llamar load_model() primero.")

        if features.ndim == 1:
            features = features.reshape(1, -1)

        probability = self.model.predict_proba(features)[0]
        is_cherry = probability >= self.confidence_threshold

        return {
            "is_cherry": bool(is_cherry),
            "confidence": float(probability),
            "threshold": self.confidence_threshold,
        }

    def predict_batch(self, feature_vectors: list[np.ndarray]) -> list[dict]:
        """
        Predicción en batch para múltiples parcelas.

        Args:
            feature_vectors: lista de vectores de features.

        Returns:
            Lista de resultados.
        """
        results = []
        for i, features in enumerate(feature_vectors):
            try:
                result = self.predict_parcela(features)
                result["index"] = i
                results.append(result)
            except Exception as e:
                logger.error(f"Error en muestra {i}: {e}")
                results.append({"index": i, "error": str(e)})

        return results


if __name__ == "__main__":
    model_path = Path("models/checkpoints/modelo_cerezo_rf.pkl")
    if model_path.exists():
        pipeline = CherryInferencePipeline(model_path=str(model_path))
        n_features = len(pipeline.model.feature_names)
        sample = np.zeros(n_features, dtype=np.float32)
        result = pipeline.predict_parcela(sample)
        print(f"Predicción de muestra nula ({n_features} features): {result}")
    else:
        print("Modelo no encontrado. Entrenar primero con: python -m src.models.train")
