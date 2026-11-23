"""Operational inference engine for GeoCropAI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

try:
    from config import (
        ACTIVE_MODEL_ALGORITHM,
        AREA_UNIT,
        AREA_UNIT_HA,
        AREA_UNIT_KM2,
        CROP,
        FRAMEWORK_NAME,
        FRAMEWORK_VERSION,
        ACTIVE_MODEL_FILE,
        MODEL_STATUS,
        MODEL_VERSION,
        M2_TO_HA,
        M2_TO_KM2,
        PIXEL_AREA_DEFAULT,
        PREDICTION_BINARY,
        PREDICTION_OUTPUT,
        PREDICTION_STACK_FILE,
        PREDICTION_SUMMARY_JSON,
        PREDICTION_SUMMARY_TXT,
        PREDICTOR_VERSION,
        SAVE_PREDICTION_SUMMARY,
        ACTIVE_THRESHOLD_FILE,
        ACTIVE_VARIABLES_FILE,
    )
except ImportError:
    from ..config import (  # type: ignore
        ACTIVE_MODEL_ALGORITHM,
        AREA_UNIT,
        AREA_UNIT_HA,
        AREA_UNIT_KM2,
        CROP,
        FRAMEWORK_NAME,
        FRAMEWORK_VERSION,
        ACTIVE_MODEL_FILE,
        MODEL_STATUS,
        MODEL_VERSION,
        M2_TO_HA,
        M2_TO_KM2,
        PIXEL_AREA_DEFAULT,
        PREDICTION_BINARY,
        PREDICTION_OUTPUT,
        PREDICTION_STACK_FILE,
        PREDICTION_SUMMARY_JSON,
        PREDICTION_SUMMARY_TXT,
        PREDICTOR_VERSION,
        SAVE_PREDICTION_SUMMARY,
        ACTIVE_THRESHOLD_FILE,
        ACTIVE_VARIABLES_FILE,
    )

try:
    from .utils import (
        Timer,
        ensure_parent_dir,
        load_pickle,
        print_header,
        print_info,
        print_success,
        print_warning,
        save_json,
        save_txt,
        validate_file_exists,
    )
except ImportError:
    from utils import (  # type: ignore
        Timer,
        ensure_parent_dir,
        load_pickle,
        print_header,
        print_info,
        print_success,
        print_warning,
        save_json,
        save_txt,
        validate_file_exists,
    )


PROBABILITY_NODATA = -9999.0
BINARY_NODATA = 255
INPUT_NODATA = -9999.0


@dataclass(slots=True)
class StackMetadata:
    """Metadata extracted from the input raster stack."""

    width: int
    height: int
    count: int
    crs: Any
    transform: Any
    profile: dict[str, Any]
    band_names: list[str]
    resolution_x: float
    resolution_y: float
    is_projected: bool


class InferenceEngine:
    """Apply a trained model over a multiband raster stack."""

    def __init__(
        self,
        stack_file: str | Path | None = None,
        model_file: str | Path | None = None,
        variables_file: str | Path | None = None,
        threshold_file: str | Path | None = None,
        probability_output: str | Path | None = None,
        binary_output: str | Path | None = None,
        chunk_size: int = 500_000,
    ) -> None:
        """Initialize the inference engine with optional custom paths."""

        self.stack_file = Path(stack_file) if stack_file is not None else Path(PREDICTION_STACK_FILE)
        self.model_file = (
            Path(model_file) if model_file is not None else Path(ACTIVE_MODEL_FILE)
        )
        self.variables_file = (
            Path(variables_file)
            if variables_file is not None
            else Path(ACTIVE_VARIABLES_FILE)
        )
        self.threshold_file = (
            Path(threshold_file)
            if threshold_file is not None
            else Path(ACTIVE_THRESHOLD_FILE)
        )
        self.probability_output = (
            Path(probability_output)
            if probability_output is not None
            else Path(PREDICTION_OUTPUT)
        )
        self.binary_output = (
            Path(binary_output) if binary_output is not None else Path(PREDICTION_BINARY)
        )
        self.chunk_size = int(chunk_size)

        if self.chunk_size <= 0:
            raise ValueError("chunk_size debe ser un entero positivo.")

        self.summary_txt = Path(PREDICTION_SUMMARY_TXT)
        self.summary_json = Path(PREDICTION_SUMMARY_JSON)
        self.model: Any | None = None
        self.variables: list[str] = []
        self.threshold: float = 0.0
        self.stack_metadata: StackMetadata | None = None
        self.band_index_map: dict[str, int] = {}
        self.ordered_band_indexes: list[int] = []
        self.statistics: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}
        self.processing_time_seconds: float = 0.0

    def validate_inputs(self) -> None:
        """Validate that all required input files exist."""

        print_info("Validando archivos de entrada...")
        validate_file_exists(self.stack_file)
        validate_file_exists(self.model_file)
        validate_file_exists(self.variables_file)
        validate_file_exists(self.threshold_file)

    def load_artifacts(self) -> None:
        """Load model, variables, and threshold artifacts."""

        print_info("Cargando artefactos del modelo...")
        self.model = load_pickle(self.model_file)
        loaded_variables = load_pickle(self.variables_file)
        loaded_threshold = load_pickle(self.threshold_file)

        if not isinstance(loaded_variables, list) or not loaded_variables:
            raise ValueError("variables_file debe contener una lista no vacia.")

        if not hasattr(self.model, "predict_proba"):
            raise ValueError("El modelo cargado no implementa predict_proba().")

        if not isinstance(loaded_threshold, (int, float, np.integer, np.floating)):
            raise ValueError("threshold_file debe contener un valor numerico.")

        threshold = float(loaded_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("El threshold debe estar entre 0 y 1.")

        self.variables = [str(variable) for variable in loaded_variables]
        self.threshold = threshold

    def inspect_stack(self) -> None:
        """Inspect the input raster stack and capture its metadata."""

        print_info("Inspeccionando stack raster...")
        with rasterio.open(self.stack_file) as src:
            descriptions = list(src.descriptions)

            if any(description is None or not str(description).strip() for description in descriptions):
                raise ValueError(
                    "El stack contiene descripciones de bandas vacias o None."
                )

            crs = src.crs
            is_projected = bool(crs and crs.is_projected)
            self.stack_metadata = StackMetadata(
                width=src.width,
                height=src.height,
                count=src.count,
                crs=crs,
                transform=src.transform,
                profile=src.profile.copy(),
                band_names=self._normalize_band_names(descriptions),
                resolution_x=abs(src.res[0]),
                resolution_y=abs(src.res[1]),
                is_projected=is_projected,
            )

        print_info(
            f"Stack detectado: {self.stack_metadata.width} x "
            f"{self.stack_metadata.height} px, {self.stack_metadata.count} bandas."
        )

    def validate_bands(self) -> None:
        """Validate that all required model variables exist in the raster stack."""

        if self.stack_metadata is None:
            raise ValueError("Debes ejecutar inspect_stack() antes de validate_bands().")

        print_info("Validando variables contra las bandas del stack...")
        band_counts: dict[str, int] = {}
        for band_name in self.stack_metadata.band_names:
            key = band_name.casefold()
            band_counts[key] = band_counts.get(key, 0) + 1
        ambiguous_bands = [
            variable for variable in self.variables
            if band_counts.get(variable.casefold(), 0) > 1
        ]
        if ambiguous_bands:
            raise ValueError(
                "El stack contiene bandas requeridas con nombres ambiguos o duplicados:\n"
                + "\n".join(ambiguous_bands)
            )

        self.band_index_map = {
            band_name: index + 1
            for index, band_name in enumerate(self.stack_metadata.band_names)
        }
        missing_bands = [
            variable for variable in self.variables if variable not in self.band_index_map
        ]

        if missing_bands:
            missing_details = "\n".join(missing_bands)
            raise ValueError(
                "Faltan las siguientes bandas requeridas por el modelo:\n"
                f"{missing_details}"
            )

        self.ordered_band_indexes = [
            self.band_index_map[variable] for variable in self.variables
        ]

        print_info(f"Variables validadas: {len(self.variables)}")

    def predict(self) -> None:
        """Generate probability and binary rasters using chunked inference."""

        if self.stack_metadata is None:
            raise ValueError("Debes ejecutar inspect_stack() antes de predict().")

        probability_profile = self._build_output_profile(output_kind="probability")
        binary_profile = self._build_output_profile(output_kind="binary")

        ensure_parent_dir(self.probability_output)
        ensure_parent_dir(self.binary_output)

        total_pixels = self.stack_metadata.width * self.stack_metadata.height
        total_chunks = max(1, int(np.ceil(total_pixels / self.chunk_size)))

        print_info("Iniciando inferencia por bloques...")

        aggregates = {
            "pixels_total": int(total_pixels),
            "pixels_valid": 0,
            "pixels_nodata": 0,
            "pixels_positive": 0,
            "pixels_negative": 0,
            "probability_sum": 0.0,
            "probability_min": None,
            "probability_max": None,
        }

        with rasterio.open(self.stack_file) as src:
            with rasterio.open(self.probability_output, "w", **probability_profile) as prob_dst:
                with rasterio.open(self.binary_output, "w", **binary_profile) as bin_dst:
                    for chunk_number, window in enumerate(self._iter_windows(), start=1):
                        feature_matrix, valid_mask = self._prepare_feature_matrix(src, window)
                        probability_chunk, binary_chunk = self._predict_in_chunks(
                            feature_matrix=feature_matrix,
                            valid_mask=valid_mask,
                            window=window,
                        )

                        prob_dst.write(probability_chunk, 1, window=window)
                        bin_dst.write(binary_chunk, 1, window=window)

                        self._update_statistics(
                            aggregates=aggregates,
                            probability_chunk=probability_chunk,
                            binary_chunk=binary_chunk,
                        )

                        if chunk_number == 1 or chunk_number == total_chunks or chunk_number % 10 == 0:
                            print_info(
                                f"Bloque {chunk_number}/{total_chunks} procesado."
                            )

        self.statistics = self.calculate_statistics(aggregates)

    def calculate_statistics(self, aggregates: dict[str, Any]) -> dict[str, Any]:
        """Calculate prediction statistics from streaming aggregates."""

        if self.stack_metadata is None:
            raise ValueError(
                "Debes ejecutar inspect_stack() antes de calcular estadisticas."
            )

        resolution_x = self.stack_metadata.resolution_x
        resolution_y = self.stack_metadata.resolution_y
        area_is_approximate = not self.stack_metadata.is_projected

        if area_is_approximate:
            print_warning(
                "El CRS del raster no es proyectado; se usara PIXEL_AREA_DEFAULT "
                "como aproximacion de area por pixel."
            )
            pixel_area_m2 = float(PIXEL_AREA_DEFAULT)
        else:
            pixel_area_m2 = float(resolution_x * resolution_y)

        pixels_valid = int(aggregates["pixels_valid"])
        pixels_positive = int(aggregates["pixels_positive"])
        pixels_negative = int(aggregates["pixels_negative"])

        if pixels_valid > 0:
            probability_mean = float(aggregates["probability_sum"] / pixels_valid)
            probability_min = float(aggregates["probability_min"])
            probability_max = float(aggregates["probability_max"])
        else:
            probability_mean = 0.0
            probability_min = 0.0
            probability_max = 0.0

        area_positive_m2 = float(pixels_positive * pixel_area_m2)
        coverage_percent = (
            float((pixels_positive / pixels_valid) * 100.0) if pixels_valid > 0 else 0.0
        )

        return {
            "pixels_total": int(aggregates["pixels_total"]),
            "pixels_valid": pixels_valid,
            "pixels_nodata": int(aggregates["pixels_nodata"]),
            "pixels_positive": pixels_positive,
            "pixels_negative": pixels_negative,
            "pixel_size_x": float(resolution_x),
            "pixel_size_y": float(resolution_y),
            "pixel_area_m2": pixel_area_m2,
            "area_positive_m2": area_positive_m2,
            "area_positive_ha": float(area_positive_m2 / M2_TO_HA),
            "area_positive_km2": float(area_positive_m2 / M2_TO_KM2),
            "coverage_percent": coverage_percent,
            "probability_min": probability_min,
            "probability_max": probability_max,
            "probability_mean": probability_mean,
            "threshold": float(self.threshold),
            "area_is_approximate": area_is_approximate,
        }

    def build_summary(self) -> dict[str, Any]:
        """Build the inference summary payload."""

        if self.stack_metadata is None:
            raise ValueError("No hay metadata del stack para construir el resumen.")

        summary = {
            "framework": FRAMEWORK_NAME,
            "framework_version": FRAMEWORK_VERSION,
            "predictor_version": PREDICTOR_VERSION,
            "model_version": MODEL_VERSION,
            "model_status": MODEL_STATUS,
            "algorithm": ACTIVE_MODEL_ALGORITHM,
            "crop": CROP,
            "stack_file": str(self.stack_file),
            "model_file": str(self.model_file),
            "variables_file": str(self.variables_file),
            "threshold_file": str(self.threshold_file),
            "probability_output": str(self.probability_output),
            "binary_output": str(self.binary_output),
            "variables_count": len(self.variables),
            "raster_width": self.stack_metadata.width,
            "raster_height": self.stack_metadata.height,
            "raster_crs": str(self.stack_metadata.crs),
            "raster_transform": str(self.stack_metadata.transform),
            **self.statistics,
            "processing_time_seconds": float(self.processing_time_seconds),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.summary = summary
        return summary

    def export_outputs(self) -> None:
        """Export summary files for the generated inference outputs."""

        if not self.summary:
            raise ValueError("Debes construir el resumen antes de exportarlo.")

        if SAVE_PREDICTION_SUMMARY:
            save_json(self.summary, self.summary_json)
            save_txt(self._build_summary_text(), self.summary_txt)
            print_success(f"Resumen JSON generado: {self.summary_json}")
            print_success(f"Resumen TXT generado: {self.summary_txt}")
        else:
            print_warning(
                "SAVE_PREDICTION_SUMMARY=False; no se exportaran resumenes TXT/JSON."
            )

        print_success(f"Raster de probabilidades generado: {self.probability_output}")
        print_success(f"Raster binario generado: {self.binary_output}")

    def run(self) -> dict[str, Any]:
        """Execute the full operational inference workflow."""

        print_header("OPERATIONAL INFERENCE ENGINE")
        timer = Timer()

        self.validate_inputs()
        self.load_artifacts()
        self.inspect_stack()
        self.validate_bands()
        self.predict()
        self.processing_time_seconds = timer.stop()
        summary = self.build_summary()
        self.export_outputs()
        return summary

    def _prepare_feature_matrix(
        self,
        src: rasterio.io.DatasetReader,
        window: Window,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Read a raster window and prepare a feature matrix for valid pixels only."""

        block = src.read(self.ordered_band_indexes, window=window, masked=True)
        values = np.asarray(block.data)
        valid_mask = (
            ~np.any(np.ma.getmaskarray(block), axis=0)
            & np.all(np.isfinite(values), axis=0)
            & ~np.any(values == INPUT_NODATA, axis=0)
        )

        rows = int(window.height)
        cols = int(window.width)
        total_window_pixels = rows * cols

        reshaped = np.moveaxis(values, 0, -1).reshape(total_window_pixels, len(self.variables))
        valid_flat_mask = valid_mask.reshape(total_window_pixels)
        valid_values = reshaped[valid_flat_mask]
        feature_matrix = pd.DataFrame(valid_values, columns=self.variables)

        return feature_matrix, valid_mask

    def _predict_in_chunks(
        self,
        feature_matrix: pd.DataFrame,
        valid_mask: np.ndarray,
        window: Window,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict probabilities and classes for a prepared feature matrix."""

        rows = int(window.height)
        cols = int(window.width)

        probability_chunk = np.full(
            (rows, cols),
            fill_value=PROBABILITY_NODATA,
            dtype=np.float32,
        )
        binary_chunk = np.full(
            (rows, cols),
            fill_value=BINARY_NODATA,
            dtype=np.uint8,
        )

        valid_pixels = int(valid_mask.sum())
        if valid_pixels == 0:
            return probability_chunk, binary_chunk

        if self.model is None:
            raise ValueError("El modelo no ha sido cargado.")

        probabilities = self.model.predict_proba(feature_matrix)[:, 1].astype(np.float32)
        predictions = (probabilities >= self.threshold).astype(np.uint8)

        valid_flat_mask = valid_mask.reshape(rows * cols)
        probability_chunk.reshape(rows * cols)[valid_flat_mask] = probabilities
        binary_chunk.reshape(rows * cols)[valid_flat_mask] = predictions

        return probability_chunk, binary_chunk

    def _build_output_profile(self, output_kind: str) -> dict[str, Any]:
        """Build a raster output profile for probabilities or binary predictions."""

        if self.stack_metadata is None:
            raise ValueError("No hay metadata del stack para construir el perfil.")

        profile = self.stack_metadata.profile.copy()
        profile.update(
            count=1,
            compress="lzw",
        )

        if output_kind == "probability":
            profile.update(dtype="float32", nodata=PROBABILITY_NODATA)
        elif output_kind == "binary":
            profile.update(dtype="uint8", nodata=BINARY_NODATA)
        else:
            raise ValueError(f"Tipo de salida no soportado: {output_kind}")

        return profile

    def _normalize_band_names(self, band_names: list[str | None]) -> list[str]:
        """Normalize band names by stripping whitespace."""

        normalized_names: list[str] = []
        for band_name in band_names:
            if band_name is None:
                raise ValueError("Se detecto una descripcion de banda None.")

            clean_name = str(band_name).strip()
            if not clean_name:
                raise ValueError("Se detecto una descripcion de banda vacia.")

            normalized_names.append(clean_name)

        return normalized_names

    def _iter_windows(self) -> list[Window]:
        """Build windows sized approximately by the configured chunk size."""

        if self.stack_metadata is None:
            raise ValueError("No hay metadata del stack para iterar ventanas.")

        width = self.stack_metadata.width
        height = self.stack_metadata.height
        rows_per_chunk = max(1, self.chunk_size // width)

        windows: list[Window] = []
        for row_start in range(0, height, rows_per_chunk):
            row_count = min(rows_per_chunk, height - row_start)
            windows.append(Window(col_off=0, row_off=row_start, width=width, height=row_count))

        return windows

    def _update_statistics(
        self,
        aggregates: dict[str, Any],
        probability_chunk: np.ndarray,
        binary_chunk: np.ndarray,
    ) -> None:
        """Update streaming statistics with a predicted chunk."""

        valid_mask = binary_chunk != BINARY_NODATA
        valid_probabilities = probability_chunk[valid_mask]
        valid_predictions = binary_chunk[valid_mask]

        pixels_valid = int(valid_mask.sum())
        pixels_nodata = int((~valid_mask).sum())
        pixels_positive = int(np.count_nonzero(valid_predictions == 1))
        pixels_negative = int(np.count_nonzero(valid_predictions == 0))

        aggregates["pixels_valid"] += pixels_valid
        aggregates["pixels_nodata"] += pixels_nodata
        aggregates["pixels_positive"] += pixels_positive
        aggregates["pixels_negative"] += pixels_negative

        if pixels_valid > 0:
            chunk_min = float(valid_probabilities.min())
            chunk_max = float(valid_probabilities.max())
            aggregates["probability_sum"] += float(valid_probabilities.sum())

            if aggregates["probability_min"] is None:
                aggregates["probability_min"] = chunk_min
            else:
                aggregates["probability_min"] = min(aggregates["probability_min"], chunk_min)

            if aggregates["probability_max"] is None:
                aggregates["probability_max"] = chunk_max
            else:
                aggregates["probability_max"] = max(aggregates["probability_max"], chunk_max)

    def _build_summary_text(self) -> str:
        """Build a human-readable TXT summary."""

        summary = self.summary
        return "\n".join(
            [
                "=" * 60,
                f"{FRAMEWORK_NAME}",
                "OPERATIONAL INFERENCE SUMMARY",
                "=" * 60,
                "",
                f"Modelo utilizado    : {Path(summary['model_file']).name}",
                f"Estado del modelo   : {summary['model_status']}",
                f"Algoritmo           : {summary['algorithm']}",
                f"Cultivo             : {summary['crop']}",
                f"Stack procesado     : {summary['stack_file']}",
                f"Threshold           : {summary['threshold']:.4f}",
                f"Cantidad de bandas  : {summary['variables_count']}",
                "",
                f"Pixeles totales     : {summary['pixels_total']:,}",
                f"Pixeles validos     : {summary['pixels_valid']:,}",
                f"Pixeles nodata      : {summary['pixels_nodata']:,}",
                f"Pixeles detectados  : {summary['pixels_positive']:,}",
                f"Pixeles negativos   : {summary['pixels_negative']:,}",
                "",
                f"Superficie estimada : {summary['area_positive_m2']:,.2f} {AREA_UNIT}",
                f"Superficie estimada : {summary['area_positive_ha']:,.4f} {AREA_UNIT_HA}",
                f"Superficie estimada : {summary['area_positive_km2']:,.6f} {AREA_UNIT_KM2}",
                f"Cobertura           : {summary['coverage_percent']:.4f}%",
                f"Probabilidad minima : {summary['probability_min']:.6f}",
                f"Probabilidad maxima : {summary['probability_max']:.6f}",
                f"Probabilidad media  : {summary['probability_mean']:.6f}",
                f"Area aproximada     : {summary['area_is_approximate']}",
                "",
                f"Duracion            : {summary['processing_time_seconds']:.2f} s",
                f"Fecha               : {summary['date']}",
                "",
                f"Salida probabilidad : {summary['probability_output']}",
                f"Salida binaria      : {summary['binary_output']}",
                f"Salida TXT          : {self.summary_txt}",
                f"Salida JSON         : {self.summary_json}",
                "=" * 60,
            ]
        )
