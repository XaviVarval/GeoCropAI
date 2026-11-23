"""
Schemas Pydantic para validación de datos de la API.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# --- Parcelas ---

class ParcelaBase(BaseModel):
    """Base schema para parcela."""
    region: str = Field(..., description="Región administrativa")
    comuna: Optional[str] = Field(None, description="Comuna")
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    area_ha: float = Field(..., gt=0, description="Área en hectáreas")


class ParcelaResponse(ParcelaBase):
    """Respuesta con datos de una parcela detectada."""
    id: int
    is_cherry: bool
    confidence: float = Field(..., ge=0, le=1)
    detection_date: datetime
    ndvi_mean: Optional[float] = None
    ndre_mean: Optional[float] = None
    model_version: str = "0.1.0"

    class Config:
        from_attributes = True


class ParcelaSearchParams(BaseModel):
    """Parámetros de búsqueda de parcelas."""
    region: Optional[str] = None
    fecha_inicio: Optional[datetime] = None
    fecha_fin: Optional[datetime] = None
    confidence_min: Optional[float] = Field(None, ge=0, le=1)
    area_min_ha: Optional[float] = Field(None, gt=0)
    area_max_ha: Optional[float] = Field(None, gt=0)
    only_cherry: bool = True
    limit: int = Field(50, ge=1, le=500)
    offset: int = Field(0, ge=0)


# --- Análisis ---

class AnalisisComparacion(BaseModel):
    """Request para comparar parcelas."""
    parcela_ids: list[int] = Field(..., min_length=2, max_length=10)
    indices: list[str] = Field(
        default=["NDVI", "NDRE", "SAVI"],
        description="Índices a comparar",
    )


class IndiceEspectral(BaseModel):
    """Valor de un índice espectral."""
    nombre: str
    valor: float
    fecha: datetime
    descripcion: Optional[str] = None


class HistorialParcela(BaseModel):
    """Serie temporal de una parcela."""
    parcela_id: int
    indices: list[IndiceEspectral]
    fechas: list[datetime]


# --- Estadísticas ---

class EstadisticasRegion(BaseModel):
    """Estadísticas agregadas por región."""
    region: str
    total_parcelas: int
    parcelas_cerezo: int
    superficie_total_ha: float
    superficie_cerezo_ha: float
    ndvi_promedio: float
    confidence_promedio: float
    fecha_actualizacion: datetime


# --- Inferencia ---

class InferenciaRequest(BaseModel):
    """Request para ejecutar inferencia."""
    bbox: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box [lon_min, lat_min, lon_max, lat_max]",
    )
    fecha: Optional[datetime] = None
    model_type: str = Field("baseline_rf", description="Tipo de modelo")


class InferenciaResponse(BaseModel):
    """Respuesta de inferencia."""
    parcelas_detectadas: int
    superficie_detectada_ha: float
    confidence_promedio: float
    tiempo_procesamiento_s: float
    model_type: str
    model_version: str


# --- Entrenamiento / Gestor de Modelos ---

class EntrenamientoRequest(BaseModel):
    """
    Hiperparámetros para generar un nuevo checkpoint candidato con el algoritmo
    elegido (Random Forest o XGBoost — ver `src.models.registry.available_model_types()`).

    Los campos no aplicables al algoritmo seleccionado se ignoran (ej. `learning_rate`
    no tiene efecto si `model_type="random_forest"`).
    """
    model_type: str = Field(
        "random_forest", description="Algoritmo a entrenar: 'random_forest' | 'xgboost'"
    )
    n_estimators: int = Field(500, ge=10, le=1000, description="Número de árboles")
    max_depth: Optional[int] = Field(
        None, ge=1, le=100,
        description="Profundidad máxima (vacío = sin límite en Random Forest; 6 por defecto en XGBoost)",
    )
    min_samples_split: int = Field(2, ge=2, le=50, description="Solo Random Forest")
    min_samples_leaf: int = Field(
        1, ge=1, le=50,
        description="Random Forest: mín. muestras por hoja. XGBoost: min_child_weight.",
    )
    random_state: int = Field(42, ge=0)
    test_size: float = Field(0.30, gt=0.05, lt=0.5, description="Proporción del split de test")
    nombre: Optional[str] = Field(None, description="Nombre descriptivo opcional para identificar el experimento")
    learning_rate: Optional[float] = Field(None, gt=0, le=1.0, description="Solo XGBoost")
    subsample: Optional[float] = Field(None, gt=0, le=1.0, description="Solo XGBoost")
    colsample_bytree: Optional[float] = Field(None, gt=0, le=1.0, description="Solo XGBoost")
