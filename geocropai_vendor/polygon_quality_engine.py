"""Standalone polygon quality engine for GeoCropAI Sprint 4.

This module mirrors the shape quality scoring behavior currently implemented in
PredictionVectorizer.calculate_geometry_score(), without integrating into the
official runtime pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import pandas as pd
from pandas.api.types import is_numeric_dtype

from config import (
    SHAPE_IDEAL_AREA_M2,
    SHAPE_IDEAL_ASPECT_RATIO,
    SHAPE_MAX_RECTANGULARITY,
    SHAPE_MIN_AREA_M2,
    SHAPE_MIN_RECTANGULARITY,
    WEIGHT_AREA,
    WEIGHT_ASPECT_RATIO,
    WEIGHT_CIRCULARITY,
    WEIGHT_COMPACTNESS,
    WEIGHT_RECTANGULARITY,
)


REQUIRED_METRIC_COLUMNS = [
    "area_m2",
    "compactness",
    "circularity",
    "rectangularity",
    "aspect_ratio",
]

QUALITY_COLUMNS = [
    "quality_score",
    "quality_class",
    "quality_rank",
    "quality_percentile",
]

QUALITY_DISTRIBUTION_KEYS = {
    "excellent": "Excellent",
    "very_good": "Very Good",
    "good": "Good",
    "fair": "Fair",
    "poor": "Poor",
    "very_poor": "Very Poor",
}


@dataclass(frozen=True)
class PolygonQualityResult:
    """Result returned by PolygonQualityEngine."""

    polygons: gpd.GeoDataFrame
    statistics: dict[str, object]


class PolygonQualityEngine:
    """Calculate polygon quality scores without runtime side effects."""

    def __init__(self) -> None:
        """Initialize the quality-score configuration used by the vectorizer."""

        self.config: dict[str, dict[str, Any]] = {
            "quality_score": {
                "min_area_m2": SHAPE_MIN_AREA_M2,
                "ideal_area_m2": SHAPE_IDEAL_AREA_M2,
                "min_rectangularity": SHAPE_MIN_RECTANGULARITY,
                "max_rectangularity": SHAPE_MAX_RECTANGULARITY,
                "ideal_aspect_ratio": SHAPE_IDEAL_ASPECT_RATIO,
                "weights": {
                    "area": WEIGHT_AREA,
                    "compactness": WEIGHT_COMPACTNESS,
                    "circularity": WEIGHT_CIRCULARITY,
                    "rectangularity": WEIGHT_RECTANGULARITY,
                    "aspect_ratio": WEIGHT_ASPECT_RATIO,
                },
            },
        }

    def score(self, polygons: gpd.GeoDataFrame) -> PolygonQualityResult:
        """Add current GeoCropAI quality columns to a GeoDataFrame copy."""

        self._validate_input(polygons)

        result_polygons = polygons.copy(deep=True)
        if result_polygons.empty:
            self._add_empty_quality_columns(result_polygons)
            return PolygonQualityResult(
                polygons=result_polygons,
                statistics=self._empty_statistics(),
            )

        percentile_context = self.get_quality_percentile_context(result_polygons)
        result_polygons["quality_score"] = self.calculate_quality_scores(
            result_polygons,
            percentile_context,
        )
        self.add_quality_derived_attributes(result_polygons)

        return PolygonQualityResult(
            polygons=result_polygons,
            statistics=self.calculate_statistics(result_polygons),
        )

    def _validate_input(self, polygons: gpd.GeoDataFrame) -> None:
        """Validate the explicit score input contract."""

        if not isinstance(polygons, gpd.GeoDataFrame):
            raise TypeError("polygons must be a geopandas.GeoDataFrame.")

        geometry_column = polygons._geometry_column_name
        if geometry_column is None or geometry_column not in polygons.columns:
            raise ValueError("polygons must include an active geometry column.")

        missing_columns = [
            column
            for column in REQUIRED_METRIC_COLUMNS
            if column not in polygons.columns
        ]
        if missing_columns:
            raise ValueError(
                "polygons must include required metric columns: "
                f"{', '.join(missing_columns)}."
            )

        non_numeric_columns = [
            column
            for column in REQUIRED_METRIC_COLUMNS
            if not is_numeric_dtype(polygons[column])
        ]
        if non_numeric_columns:
            raise TypeError(
                "required metric columns must be numeric: "
                f"{', '.join(non_numeric_columns)}."
            )

    def _add_empty_quality_columns(self, polygons: gpd.GeoDataFrame) -> None:
        """Create quality columns on an empty GeoDataFrame without rows."""

        polygons["quality_score"] = pd.Series(dtype="float64")
        polygons["quality_class"] = pd.Series(dtype="object")
        polygons["quality_rank"] = pd.Series(dtype="int64")
        polygons["quality_percentile"] = pd.Series(dtype="float64")

    def get_quality_percentile_context(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> dict[str, float]:
        """Return the percentile context used by current quality scoring."""

        return {
            "compactness_p05": polygons["compactness"].quantile(0.05),
            "compactness_p95": polygons["compactness"].quantile(0.95),
            "circularity_p05": polygons["circularity"].quantile(0.05),
            "circularity_p95": polygons["circularity"].quantile(0.95),
        }

    def calculate_quality_scores(
        self,
        polygons: gpd.GeoDataFrame,
        percentile_context: dict[str, float],
    ) -> list[float]:
        """Calculate the quality score for all polygons."""

        scores: list[float] = []
        for _, row in polygons.iterrows():
            scores.append(
                round(
                    self.calculate_single_quality_score(
                        row,
                        percentile_context,
                    ),
                    1,
                )
            )

        return scores

    def calculate_single_quality_score(
        self,
        row: Any,
        percentile_context: dict[str, float],
    ) -> float:
        """Calculate the current quality score for one polygon row."""

        weights = self.config["quality_score"]["weights"]

        area_score = self.calculate_area_score(row["area_m2"])
        compactness_score = self.calculate_compactness_score(
            row["compactness"],
            percentile_context,
        )
        circularity_score = self.calculate_circularity_score(
            row["circularity"],
            percentile_context,
        )
        rectangularity_score = self.calculate_rectangularity_score(
            row["rectangularity"]
        )
        aspect_score = self.calculate_aspect_score(row["aspect_ratio"])

        return (
            (area_score * weights["area"])
            + (compactness_score * weights["compactness"])
            + (circularity_score * weights["circularity"])
            + (rectangularity_score * weights["rectangularity"])
            + (aspect_score * weights["aspect_ratio"])
        ) * 100

    def calculate_area_score(self, area: float) -> float:
        """Calculate the area subscore."""

        quality_config = self.config["quality_score"]

        if area <= quality_config["min_area_m2"]:
            return 0.0

        if area <= quality_config["ideal_area_m2"]:
            return (
                (area - quality_config["min_area_m2"])
                / (
                    quality_config["ideal_area_m2"]
                    - quality_config["min_area_m2"]
                )
            )

        excess = area / quality_config["ideal_area_m2"]
        return max(0.60, 1 / excess)

    def calculate_compactness_score(
        self,
        compactness: float,
        percentile_context: dict[str, float],
    ) -> float:
        """Calculate the compactness subscore."""

        compactness_p05 = percentile_context["compactness_p05"]
        compactness_p95 = percentile_context["compactness_p95"]

        if compactness <= compactness_p05:
            return 1.0

        if compactness >= compactness_p95:
            return 0.0

        return 1 - (
            (compactness - compactness_p05)
            / (compactness_p95 - compactness_p05)
        )

    def calculate_circularity_score(
        self,
        circularity: float,
        percentile_context: dict[str, float],
    ) -> float:
        """Calculate the circularity subscore."""

        circularity_p05 = percentile_context["circularity_p05"]
        circularity_p95 = percentile_context["circularity_p95"]

        if circularity <= circularity_p05:
            return 0.0

        if circularity >= circularity_p95:
            return 1.0

        return (
            (circularity - circularity_p05)
            / (circularity_p95 - circularity_p05)
        )

    def calculate_rectangularity_score(self, rectangularity: float) -> float:
        """Calculate the rectangularity subscore."""

        quality_config = self.config["quality_score"]

        if rectangularity >= quality_config["max_rectangularity"]:
            return 1.0

        if rectangularity <= quality_config["min_rectangularity"]:
            return 0.0

        return (
            (rectangularity - quality_config["min_rectangularity"])
            / (
                quality_config["max_rectangularity"]
                - quality_config["min_rectangularity"]
            )
        )

    def calculate_aspect_score(self, aspect_ratio: float) -> float:
        """Calculate the aspect-ratio subscore."""

        ideal_aspect_ratio = self.config["quality_score"]["ideal_aspect_ratio"]
        difference = abs(aspect_ratio - ideal_aspect_ratio)
        return max(0.20, 1 - (difference / ideal_aspect_ratio))

    def add_quality_derived_attributes(self, polygons: gpd.GeoDataFrame) -> None:
        """Add quality class, rank, and percentile from quality_score."""

        scores = polygons["quality_score"]
        polygons["quality_class"] = scores.apply(self.get_quality_class)
        polygons["quality_rank"] = (
            scores.rank(method="min", ascending=False).astype(int)
        )

        polygon_count = len(polygons)
        if polygon_count <= 1:
            polygons["quality_percentile"] = 100.0
            return

        polygons["quality_percentile"] = (
            (polygon_count - polygons["quality_rank"]) / (polygon_count - 1)
        ) * 100
        polygons["quality_percentile"] = polygons["quality_percentile"].round(1)

    def get_quality_class(self, score: float) -> str:
        """Classify the quality score using current export categories."""

        if score >= 90:
            return "Excellent"
        if score >= 75:
            return "Very Good"
        if score >= 60:
            return "Good"
        if score >= 45:
            return "Fair"
        if score >= 30:
            return "Poor"
        return "Very Poor"

    def calculate_statistics(self, polygons: gpd.GeoDataFrame) -> dict[str, object]:
        """Return stage-equivalent quality statistics plus distribution."""

        if polygons.empty:
            return self._empty_statistics()

        return {
            "status": "completed",
            "enabled": True,
            "mean_quality_score": round(polygons["quality_score"].mean(), 1),
            "median_quality_score": round(polygons["quality_score"].median(), 1),
            "min_quality_score": round(polygons["quality_score"].min(), 1),
            "max_quality_score": round(polygons["quality_score"].max(), 1),
            "quality_distribution": self.get_quality_distribution(polygons),
        }

    def get_quality_distribution(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> dict[str, int]:
        """Return the current quality-class distribution keys."""

        return {
            key: int((polygons["quality_class"] == label).sum())
            for key, label in QUALITY_DISTRIBUTION_KEYS.items()
        }

    def _empty_statistics(self) -> dict[str, object]:
        """Return coherent zero-polygon statistics for isolated engine use."""

        return {
            "status": "completed",
            "enabled": True,
            "mean_quality_score": None,
            "median_quality_score": None,
            "min_quality_score": None,
            "max_quality_score": None,
            "quality_distribution": {
                key: 0 for key in QUALITY_DISTRIBUTION_KEYS
            },
        }
