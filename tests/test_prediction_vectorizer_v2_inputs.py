"""Tests for PredictionVectorizerV2 Phase 1 input adapters and context."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    ACTIVE_THRESHOLD_FILE,
    FRAMEWORK_VERSION,
    PREDICTION_BINARY,
    PREDICTION_OUTPUT,
    VECTOR_GEOJSON,
    VECTOR_GPKG,
    VECTOR_SHP,
    VECTORIZATION_SUMMARY_JSON,
    VECTORIZATION_SUMMARY_TXT,
    VECTORIZER_VERSION,
)
from src.operational_pipeline import OperationalPipeline  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402
from src.prediction_vectorizer_v2 import (  # noqa: E402
    OperationalVectorizationInput,
    PredictionVectorizerContext,
    PredictionVectorizerV2,
    StandaloneVectorizationInput,
    VectorizationInputAdapterResult,
    VectorizationMode,
    VectorizationOutputPaths,
)


TRANSFORM = from_origin(-70.0, -33.0, 0.0001, 0.0001)


def write_probability_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = "EPSG:4326",
    nodata: float | None = None,
) -> None:
    """Write a tiny probability raster fixture."""

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=str(data.dtype),
        crs=crs,
        transform=TRANSFORM,
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)


def write_binary_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = "EPSG:4326",
    nodata: int | None = 255,
) -> None:
    """Write a tiny binary raster fixture."""

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=str(data.dtype),
        crs=crs,
        transform=TRANSFORM,
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)


def write_threshold_file(path: Path, value: object) -> None:
    """Persist a threshold fixture with joblib, like V1 does."""

    joblib.dump(value, path)


def make_probability_data() -> np.ndarray:
    """Create a deterministic probability raster."""

    return np.array(
        [
            [0.10, 0.49, 0.50],
            [0.51, 0.90, 0.20],
            [0.80, 0.05, 0.70],
        ],
        dtype=np.float32,
    )


def make_binary_data_with_nodata() -> np.ndarray:
    """Create a deterministic binary raster with nodata and non-detections."""

    return np.array(
        [
            [0, 1, 255],
            [1, 0, 255],
            [0, 1, 1],
        ],
        dtype=np.uint8,
    )


def load_v1_standalone_equivalent(
    probability_raster: Path,
    threshold_file: Path,
) -> PredictionVectorizer:
    """Run the current V1 standalone input-loading path only."""

    vectorizer = PredictionVectorizer()
    vectorizer.prediction_file = probability_raster
    vectorizer.threshold_file = threshold_file
    vectorizer.validate_inputs()
    vectorizer.load_prediction()
    vectorizer.create_binary_mask()
    return vectorizer


def load_operational_helper_equivalent(
    binary_raster: Path,
    threshold: object,
) -> PredictionVectorizer:
    """Run the current OperationalPipeline binary-loader helper only."""

    pipeline = OperationalPipeline(run_inference_stage=False)
    pipeline.binary_raster_path = binary_raster
    pipeline.inference_summary = {"threshold": threshold}
    vectorizer = PredictionVectorizer()
    pipeline._load_binary_raster_into_vectorizer(vectorizer)
    return vectorizer


def assert_adapter_matches_v1(
    adapter_result: VectorizationInputAdapterResult,
    vectorizer: PredictionVectorizer,
) -> None:
    """Compare adapter outputs against the current V1 behavior."""

    assert adapter_result.prediction_file == vectorizer.prediction_file
    assert adapter_result.threshold == float(vectorizer.threshold)
    assert adapter_result.profile == vectorizer.profile
    assert adapter_result.transform == vectorizer.transform
    assert str(adapter_result.crs) == str(vectorizer.crs)
    assert adapter_result.bounds == vectorizer.bounds
    assert np.array_equal(adapter_result.prediction, vectorizer.prediction)
    assert np.array_equal(adapter_result.binary, vectorizer.binary)
    assert adapter_result.binary.dtype == vectorizer.binary.dtype
    assert adapter_result.binary_statistics == vectorizer.binary_statistics


def test_prediction_vectorizer_v2_constructor_defaults_and_explicit_paths(
    tmp_path: Path,
) -> None:
    """Constructor stores explicit output paths and creates no files."""

    before_files = set(tmp_path.iterdir())
    explicit_paths = VectorizationOutputPaths(
        gpkg=tmp_path / "custom.gpkg",
        shp=tmp_path / "custom.shp",
        geojson=tmp_path / "custom.geojson",
        summary_txt=tmp_path / "custom.txt",
        summary_json=tmp_path / "custom.json",
    )

    default_vectorizer = PredictionVectorizerV2()
    explicit_vectorizer = PredictionVectorizerV2(output_paths=explicit_paths)

    assert default_vectorizer.output_paths == VectorizationOutputPaths.from_config()
    assert explicit_vectorizer.output_paths == explicit_paths
    assert default_vectorizer.default_inputs == {
        "standalone_probability_raster": Path(PREDICTION_OUTPUT),
        "standalone_threshold_file": Path(ACTIVE_THRESHOLD_FILE),
        "operational_binary_raster": Path(PREDICTION_BINARY),
    }
    assert set(default_vectorizer.future_engine_dependencies) == {
        "spatial_processing_engine",
        "geometry_metrics_engine",
        "polygon_quality_engine",
        "export_engine",
        "reporting_engine",
    }
    assert set(tmp_path.iterdir()) == before_files


def test_prediction_vectorizer_v2_output_paths_from_config_and_immutability() -> None:
    """Output-path contract is explicit, typed, extension-checked, and frozen."""

    output_paths = VectorizationOutputPaths.from_config()

    assert output_paths == VectorizationOutputPaths(
        gpkg=Path(VECTOR_GPKG),
        shp=Path(VECTOR_SHP),
        geojson=Path(VECTOR_GEOJSON),
        summary_txt=Path(VECTORIZATION_SUMMARY_TXT),
        summary_json=Path(VECTORIZATION_SUMMARY_JSON),
    )
    assert isinstance(output_paths.gpkg, Path)
    assert output_paths.gpkg.suffix == ".gpkg"
    assert output_paths.shp.suffix == ".shp"
    assert output_paths.geojson.suffix == ".geojson"
    assert output_paths.summary_txt.suffix == ".txt"
    assert output_paths.summary_json.suffix == ".json"

    with pytest.raises(dataclasses.FrozenInstanceError):
        output_paths.gpkg = Path("other.gpkg")  # type: ignore[misc]


def test_prediction_vectorizer_v2_load_standalone_input_normal(
    tmp_path: Path,
) -> None:
    """Standalone adapter loads probabilities, threshold, metadata, and stats."""

    probability_raster = tmp_path / "probability.tif"
    threshold_file = tmp_path / "threshold.pkl"
    write_probability_raster(probability_raster, make_probability_data())
    write_threshold_file(threshold_file, 0.50)

    result = PredictionVectorizerV2().load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert result.mode == VectorizationMode.STANDALONE
    assert result.prediction_file == probability_raster
    assert result.threshold == 0.50
    assert result.prediction.dtype == np.float32
    assert result.binary.dtype == np.uint8
    assert str(result.crs) == "EPSG:4326"
    assert result.transform == TRANSFORM
    assert np.array_equal(result.prediction, make_probability_data())
    assert np.array_equal(
        result.binary,
        (make_probability_data() >= 0.50).astype(np.uint8),
    )
    assert result.binary_statistics == {
        "total_pixels": 9,
        "detected_pixels": 5,
        "coverage_percent": pytest.approx(55.55555555555556),
    }


def test_prediction_vectorizer_v2_load_standalone_input_ab_matches_v1(
    tmp_path: Path,
) -> None:
    """Standalone adapter matches the current V1 load+mask sequence."""

    probability_raster = tmp_path / "probability_with_nodata.tif"
    threshold_file = tmp_path / "threshold.pkl"
    data = make_probability_data().copy()
    data[0, 0] = -9999.0
    write_probability_raster(probability_raster, data, nodata=-9999.0)
    write_threshold_file(threshold_file, 0.37)

    adapter_result = PredictionVectorizerV2().load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    vectorizer = load_v1_standalone_equivalent(probability_raster, threshold_file)

    assert_adapter_matches_v1(adapter_result, vectorizer)


def test_prediction_vectorizer_v2_load_operational_input_normal(
    tmp_path: Path,
) -> None:
    """Operational adapter reproduces masked binary loading with nodata."""

    binary_raster = tmp_path / "binary.tif"
    write_binary_raster(binary_raster, make_binary_data_with_nodata())

    result = PredictionVectorizerV2().load_operational_input(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    expected_binary = np.array(
        [
            [0, 1, 0],
            [1, 0, 0],
            [0, 1, 1],
        ],
        dtype=np.uint8,
    )

    assert result.mode == VectorizationMode.OPERATIONAL
    assert result.prediction_file == binary_raster
    assert result.threshold == 0.37
    assert result.prediction.dtype == np.float32
    assert result.binary.dtype == np.uint8
    assert np.array_equal(result.binary, expected_binary)
    assert np.array_equal(result.prediction, expected_binary.astype(np.float32))
    assert result.binary_statistics == {
        "total_pixels": 9,
        "valid_pixels": 7,
        "nodata_pixels": 2,
        "detected_pixels": 4,
        "coverage_percent": pytest.approx(57.14285714285714),
    }


def test_prediction_vectorizer_v2_load_operational_input_ab_matches_helper(
    tmp_path: Path,
) -> None:
    """Operational adapter matches OperationalPipeline binary preloading."""

    binary_raster = tmp_path / "binary_ab.tif"
    write_binary_raster(binary_raster, make_binary_data_with_nodata())

    adapter_result = PredictionVectorizerV2().load_operational_input(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    vectorizer = load_operational_helper_equivalent(binary_raster, 0.37)

    assert adapter_result.mode == VectorizationMode.OPERATIONAL
    assert_adapter_matches_v1(adapter_result, vectorizer)


def test_prediction_vectorizer_v2_threshold_handling(
    tmp_path: Path,
) -> None:
    """Threshold coercion preserves current operational behavior and explicit Phase 1 rules."""

    probability_raster = tmp_path / "probability_thresholds.tif"
    write_probability_raster(probability_raster, make_probability_data())
    binary_raster = tmp_path / "binary_thresholds.tif"
    write_binary_raster(binary_raster, make_binary_data_with_nodata())
    vectorizer = PredictionVectorizerV2()

    threshold_zero = tmp_path / "threshold_zero.pkl"
    write_threshold_file(threshold_zero, 0.0)
    zero_result = vectorizer.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_zero)
    )
    assert int(zero_result.binary.sum()) == zero_result.binary.size

    threshold_one = tmp_path / "threshold_one.pkl"
    write_threshold_file(threshold_one, 1.0)
    one_result = vectorizer.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_one)
    )
    assert int(one_result.binary.sum()) == 0

    threshold_string = tmp_path / "threshold_string.pkl"
    write_threshold_file(threshold_string, "0.50")
    string_result = vectorizer.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_string)
    )
    assert string_result.threshold == 0.50

    threshold_negative = tmp_path / "threshold_negative.pkl"
    write_threshold_file(threshold_negative, -0.5)
    negative_result = vectorizer.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_negative)
    )
    assert int(negative_result.binary.sum()) == negative_result.binary.size

    threshold_large = tmp_path / "threshold_large.pkl"
    write_threshold_file(threshold_large, 1.5)
    large_result = vectorizer.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_large)
    )
    assert int(large_result.binary.sum()) == 0

    threshold_bad = tmp_path / "threshold_bad.pkl"
    write_threshold_file(threshold_bad, "not-a-number")
    with pytest.raises(TypeError, match="numeric"):
        vectorizer.load_standalone_input(
            StandaloneVectorizationInput(probability_raster, threshold_bad)
        )

    with pytest.raises(TypeError, match="numeric"):
        vectorizer.load_operational_input(
            OperationalVectorizationInput(binary_raster, None)  # type: ignore[arg-type]
        )

    bool_result = vectorizer.load_operational_input(
        OperationalVectorizationInput(binary_raster, True)
    )
    assert bool_result.threshold == 1.0


def test_prediction_vectorizer_v2_raster_without_crs_matches_current_behavior(
    tmp_path: Path,
) -> None:
    """Missing CRS is preserved, not silently corrected, in both routes."""

    probability_raster = tmp_path / "probability_no_crs.tif"
    threshold_file = tmp_path / "threshold.pkl"
    binary_raster = tmp_path / "binary_no_crs.tif"
    write_probability_raster(probability_raster, make_probability_data(), crs=None)
    write_binary_raster(binary_raster, make_binary_data_with_nodata(), crs=None)
    write_threshold_file(threshold_file, 0.37)

    standalone_result = PredictionVectorizerV2().load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    standalone_v1 = load_v1_standalone_equivalent(probability_raster, threshold_file)
    operational_result = PredictionVectorizerV2().load_operational_input(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    operational_v1 = load_operational_helper_equivalent(binary_raster, 0.37)

    assert standalone_result.crs is None
    assert standalone_v1.crs is None
    assert operational_result.crs is None
    assert operational_v1.crs is None
    assert_adapter_matches_v1(standalone_result, standalone_v1)
    assert_adapter_matches_v1(operational_result, operational_v1)


def test_prediction_vectorizer_v2_operational_all_nodata_contract(
    tmp_path: Path,
) -> None:
    """All-nodata operational rasters produce zero detections and zero coverage."""

    binary_raster = tmp_path / "binary_all_nodata.tif"
    data = np.full((3, 3), 255, dtype=np.uint8)
    write_binary_raster(binary_raster, data, nodata=255)

    result = PredictionVectorizerV2().load_operational_input(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert np.array_equal(result.binary, np.zeros((3, 3), dtype=np.uint8))
    assert np.array_equal(result.prediction, np.zeros((3, 3), dtype=np.float32))
    assert result.binary_statistics == {
        "total_pixels": 9,
        "valid_pixels": 0,
        "nodata_pixels": 9,
        "detected_pixels": 0,
        "coverage_percent": 0.0,
    }


def test_prediction_vectorizer_v2_operational_only_value_one_is_detection(
    tmp_path: Path,
) -> None:
    """Operational loading preserves the current strict value==1 detection rule."""

    binary_raster = tmp_path / "binary_nonbinary.tif"
    data = np.array(
        [
            [0, 1, 2],
            [255, 1, 0],
        ],
        dtype=np.uint8,
    )
    write_binary_raster(binary_raster, data, nodata=255)

    result = PredictionVectorizerV2().load_operational_input(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert np.array_equal(
        result.binary,
        np.array(
            [
                [0, 1, 0],
                [0, 1, 0],
            ],
            dtype=np.uint8,
        ),
    )
    assert result.binary_statistics["valid_pixels"] == 5
    assert result.binary_statistics["nodata_pixels"] == 1
    assert result.binary_statistics["detected_pixels"] == 2


def test_prediction_vectorizer_v2_create_context_and_copy_isolation(
    tmp_path: Path,
) -> None:
    """Context creation initializes future state and breaks mutable sharing."""

    probability_raster = tmp_path / "probability_context.tif"
    threshold_file = tmp_path / "threshold_context.pkl"
    write_probability_raster(probability_raster, make_probability_data())
    write_threshold_file(threshold_file, 0.37)

    v2 = PredictionVectorizerV2()
    adapter_result = v2.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    context = v2.create_context(adapter_result)

    assert isinstance(context, PredictionVectorizerContext)
    assert context.mode == VectorizationMode.STANDALONE
    assert context.output_paths == VectorizationOutputPaths.from_config()
    assert context.gdf is None
    assert context.original_crs is None
    assert context.projected_crs is None
    assert context.utm_zone is None
    assert context.vector_statistics == {}
    assert context.processing_log == {}
    assert context.generated_files == {}
    assert context.report_files == {}
    assert context.stage_timings == {}
    assert context.summary is None
    assert context.total_runtime_seconds == 0.0
    assert context.pipeline_time_seconds == 0.0
    assert context.framework_version == FRAMEWORK_VERSION
    assert context.vectorizer_version == VECTORIZER_VERSION
    assert isinstance(context.processing_date, str)

    adapter_result.prediction[0, 0] = 999.0
    adapter_result.binary[0, 0] = 9
    adapter_result.binary_statistics["detected_pixels"] = -1
    assert context.prediction[0, 0] != 999.0
    assert context.binary[0, 0] != 9
    assert context.binary_statistics["detected_pixels"] != -1

    context.prediction[0, 1] = 777.0
    context.binary[0, 1] = 7
    context.binary_statistics["detected_pixels"] = -2
    assert adapter_result.prediction[0, 1] != 777.0
    assert adapter_result.binary[0, 1] != 7
    assert adapter_result.binary_statistics["detected_pixels"] != -2


def test_prediction_vectorizer_v2_no_side_effects_and_invalid_inputs(
    tmp_path: Path,
) -> None:
    """Phase 1 reads fixtures only, creates no outputs, and validates inputs clearly."""

    probability_raster = tmp_path / "probability_side_effects.tif"
    binary_raster = tmp_path / "binary_side_effects.tif"
    threshold_file = tmp_path / "threshold_side_effects.pkl"
    write_probability_raster(probability_raster, make_probability_data())
    write_binary_raster(binary_raster, make_binary_data_with_nodata())
    write_threshold_file(threshold_file, 0.37)

    original_config_paths = (
        Path(VECTOR_GPKG),
        Path(VECTOR_SHP),
        Path(VECTOR_GEOJSON),
        Path(VECTORIZATION_SUMMARY_TXT),
        Path(VECTORIZATION_SUMMARY_JSON),
    )
    v2 = PredictionVectorizerV2()

    standalone_result = v2.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    operational_result = v2.load_operational_input(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    v2.create_context(standalone_result)
    v2.create_context(operational_result)

    written_names = {path.name for path in tmp_path.iterdir()}
    assert written_names == {
        "probability_side_effects.tif",
        "binary_side_effects.tif",
        "threshold_side_effects.pkl",
    }
    assert (
        Path(VECTOR_GPKG),
        Path(VECTOR_SHP),
        Path(VECTOR_GEOJSON),
        Path(VECTORIZATION_SUMMARY_TXT),
        Path(VECTORIZATION_SUMMARY_JSON),
    ) == original_config_paths

    with pytest.raises(TypeError, match="StandaloneVectorizationInput"):
        v2.load_standalone_input(object())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="OperationalVectorizationInput"):
        v2.load_operational_input(object())  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError, match="raster de prediccion"):
        v2.load_standalone_input(
            StandaloneVectorizationInput(tmp_path / "missing.tif", threshold_file)
        )

    with pytest.raises(FileNotFoundError, match="threshold"):
        v2.load_standalone_input(
            StandaloneVectorizationInput(probability_raster, tmp_path / "missing.pkl")
        )

    with pytest.raises(FileNotFoundError, match="raster binario"):
        v2.load_operational_input(
            OperationalVectorizationInput(tmp_path / "missing_binary.tif", 0.37)
        )

    with pytest.raises(TypeError, match="numeric"):
        v2.load_operational_input(
            OperationalVectorizationInput(binary_raster, "0.37")  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError, match="VectorizationInputAdapterResult"):
        v2.create_context(object())  # type: ignore[arg-type]

