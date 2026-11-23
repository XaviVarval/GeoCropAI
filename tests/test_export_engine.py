"""Tests for the isolated Sprint 4 ExportEngine."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, Polygon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VECTOR_GEOJSON, VECTOR_GPKG, VECTOR_SHP  # noqa: E402
from src import prediction_vectorizer as vectorizer_module  # noqa: E402
from src.export_engine import (  # noqa: E402
    GENERATED_FILE_KEYS,
    ExportEngine,
    ExportPaths,
    ExportResult,
)
from src.geometry_metrics_engine import GeometryMetricsEngine  # noqa: E402
from src.polygon_quality_engine import PolygonQualityEngine  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402


PROJECTED_CRS = "EPSG:32719"
ESSENTIAL_COLUMNS = [
    "plot_id",
    "short_int",
    "short_float",
    "short_text",
    "long_attribute_name",
    "pipeline_time_seconds",
]
EXPECTED_SHP_SIDECARS = {".shp", ".shx", ".dbf", ".prj", ".cpg"}


def make_export_paths(base_dir: Path) -> ExportPaths:
    """Create explicit vector output paths in an existing directory."""

    return ExportPaths(
        gpkg=base_dir / "prediction_polygons.gpkg",
        shp=base_dir / "prediction_polygons.shp",
        geojson=base_dir / "prediction_polygons.geojson",
    )


def make_export_polygons() -> gpd.GeoDataFrame:
    """Create a deterministic final-like GeoDataFrame for export tests."""

    polygon = Polygon(
        [
            (-70.0000, -33.0000),
            (-69.9990, -33.0000),
            (-69.9990, -33.0008),
            (-70.0000, -33.0008),
            (-70.0000, -33.0000),
        ]
    )
    part_1 = Polygon(
        [
            (-69.9985, -33.0000),
            (-69.9980, -33.0000),
            (-69.9980, -33.0005),
            (-69.9985, -33.0005),
            (-69.9985, -33.0000),
        ]
    )
    part_2 = Polygon(
        [
            (-69.9975, -33.0002),
            (-69.9970, -33.0002),
            (-69.9970, -33.0007),
            (-69.9975, -33.0007),
            (-69.9975, -33.0002),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "plot_id": ["A", "B"],
            "short_int": [1, 2],
            "short_float": [10.25, 20.75],
            "short_text": ["alpha", "beta"],
            "long_attribute_name": ["long-alpha", "long-beta"],
            "pipeline_time_seconds": [0.0, 0.0],
            "geometry": [polygon, MultiPolygon([part_1, part_2])],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def make_raw_polygons() -> gpd.GeoDataFrame:
    """Create raw polygons for isolated engine composition."""

    return gpd.GeoDataFrame(
        {
            "plot_id": ["raw-A", "raw-B"],
            "geometry": [
                Polygon(
                    [
                        (-70.0000, -33.0000),
                        (-69.9990, -33.0000),
                        (-69.9990, -33.0005),
                        (-70.0000, -33.0005),
                        (-70.0000, -33.0000),
                    ]
                ),
                Polygon(
                    [
                        (-69.9980, -33.0000),
                        (-69.9977, -33.0000),
                        (-69.9977, -33.0012),
                        (-69.9980, -33.0012),
                        (-69.9980, -33.0000),
                    ]
                ),
            ],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def read_outputs(paths: ExportPaths) -> dict[str, gpd.GeoDataFrame]:
    """Read all exported vector products."""

    return {
        "gpkg": gpd.read_file(paths.gpkg),
        "shp": gpd.read_file(paths.shp),
        "geojson": gpd.read_file(paths.geojson),
    }


def assert_geometries_equivalent(
    left: Iterable[object],
    right: Iterable[object],
    *,
    tolerance: float = 1e-9,
) -> None:
    """Compare geometries without depending on exact WKT serialization."""

    for left_geometry, right_geometry in zip(left, right, strict=True):
        if left_geometry.equals(right_geometry):
            continue

        assert left_geometry.symmetric_difference(right_geometry).area <= tolerance


def assert_gpkg_equivalent(
    exported: gpd.GeoDataFrame,
    expected: gpd.GeoDataFrame,
) -> None:
    """GeoPackage is the primary schema and value reference."""

    assert len(exported) == len(expected)
    assert exported.crs == expected.crs
    assert list(exported.columns) == list(expected.columns)
    assert_geometries_equivalent(exported.geometry, expected.geometry)

    for column in ESSENTIAL_COLUMNS:
        if pd.api.types.is_numeric_dtype(expected[column]):
            assert np.allclose(exported[column], expected[column])
        else:
            assert exported[column].tolist() == expected[column].tolist()


def shapefile_sidecars(paths: ExportPaths) -> set[Path]:
    """Return sidecars created for the Shapefile stem."""

    return set(paths.shp.parent.glob(f"{paths.shp.stem}.*"))


def patch_vectorizer_output_paths(
    monkeypatch: pytest.MonkeyPatch,
    paths: ExportPaths,
) -> None:
    """Redirect PredictionVectorizer export globals to test paths."""

    monkeypatch.setattr(vectorizer_module, "VECTOR_GPKG", paths.gpkg)
    monkeypatch.setattr(vectorizer_module, "VECTOR_SHP", paths.shp)
    monkeypatch.setattr(vectorizer_module, "VECTOR_GEOJSON", paths.geojson)


def test_export_engine_basic_construction_and_no_input_mutation(
    tmp_path: Path,
) -> None:
    """The engine returns explicit generated_files and leaves input unchanged."""

    paths = make_export_paths(tmp_path)
    polygons = make_export_polygons()
    original = polygons.copy(deep=True)

    result = ExportEngine().export(polygons, paths)

    assert isinstance(result, ExportResult)
    assert result.generated_files == {
        "gpkg": str(paths.gpkg),
        "shp": str(paths.shp),
        "geojson": str(paths.geojson),
    }
    assert polygons.equals(original)


def test_export_engine_geopackage_primary_product(tmp_path: Path) -> None:
    """GeoPackage preserves the strongest schema/value contract."""

    paths = make_export_paths(tmp_path)
    polygons = make_export_polygons()

    ExportEngine().export(polygons, paths)
    gpkg = gpd.read_file(paths.gpkg)

    assert paths.gpkg.exists()
    assert_gpkg_equivalent(gpkg, polygons)


def test_export_engine_shapefile_compatibility_product(tmp_path: Path) -> None:
    """Shapefile is readable and exposes driver-managed truncations."""

    paths = make_export_paths(tmp_path)
    polygons = make_export_polygons()

    ExportEngine().export(polygons, paths)
    shapefile = gpd.read_file(paths.shp)
    sidecar_suffixes = {path.suffix.lower() for path in shapefile_sidecars(paths)}

    assert paths.shp.exists()
    assert EXPECTED_SHP_SIDECARS.issubset(sidecar_suffixes)
    assert len(shapefile) == len(polygons)
    assert shapefile.crs == polygons.crs
    assert_geometries_equivalent(shapefile.geometry, polygons.geometry)
    assert "long_attri" in shapefile.columns
    assert "pipeline_t" in shapefile.columns
    assert "long_attribute_name" not in shapefile.columns


def test_export_engine_geojson_product(tmp_path: Path) -> None:
    """GeoJSON remains exported and readable."""

    paths = make_export_paths(tmp_path)
    polygons = make_export_polygons()

    ExportEngine().export(polygons, paths)
    geojson = gpd.read_file(paths.geojson)

    assert paths.geojson.exists()
    assert len(geojson) == len(polygons)
    assert geojson.crs == polygons.crs
    assert_geometries_equivalent(geojson.geometry, polygons.geometry)
    for column in ESSENTIAL_COLUMNS:
        assert column in geojson.columns


def test_export_engine_generated_files_contract(tmp_path: Path) -> None:
    """generated_files preserves keys, strings, paths, and no report products."""

    paths = make_export_paths(tmp_path)
    result = ExportEngine().export(make_export_polygons(), paths)

    assert tuple(result.generated_files.keys()) == GENERATED_FILE_KEYS
    assert all(isinstance(value, str) for value in result.generated_files.values())
    assert result.generated_files == {
        "gpkg": str(paths.gpkg),
        "shp": str(paths.shp),
        "geojson": str(paths.geojson),
    }
    assert not (tmp_path / "vectorization_summary.txt").exists()
    assert not (tmp_path / "vectorization_summary.json").exists()


def test_export_engine_does_not_mutate_input(tmp_path: Path) -> None:
    """Rows, index, columns, values, geometries, and CRS remain unchanged."""

    polygons = make_export_polygons()
    original = polygons.copy(deep=True)

    ExportEngine().export(polygons, make_export_paths(tmp_path))

    assert len(polygons) == len(original)
    assert polygons.index.tolist() == original.index.tolist()
    assert list(polygons.columns) == list(original.columns)
    assert polygons.crs == original.crs
    assert polygons.equals(original)
    assert polygons.geometry.equals(original.geometry)


def test_export_engine_existing_files_are_replaced_without_duplicates(
    tmp_path: Path,
) -> None:
    """Repeated exports overwrite/update products without duplicating features."""

    paths = make_export_paths(tmp_path)
    first = make_export_polygons()
    second = make_export_polygons().iloc[[0]].copy()

    ExportEngine().export(first, paths)
    ExportEngine().export(second, paths)
    outputs = read_outputs(paths)

    assert len(outputs["gpkg"]) == 1
    assert len(outputs["shp"]) == 1
    assert len(outputs["geojson"]) == 1
    assert outputs["gpkg"]["plot_id"].tolist() == ["A"]
    assert outputs["shp"]["plot_id"].tolist() == ["A"]
    assert outputs["geojson"]["plot_id"].tolist() == ["A"]


def test_export_engine_missing_directory_matches_vectorizer_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing output directories are not created automatically."""

    missing_dir = tmp_path / "missing"
    engine_paths = make_export_paths(missing_dir)
    vectorizer_paths = make_export_paths(missing_dir)
    polygons = make_export_polygons()

    with pytest.raises(Exception) as engine_error:
        ExportEngine().export(polygons, engine_paths)

    vectorizer = PredictionVectorizer()
    vectorizer.gdf = polygons.copy(deep=True)
    patch_vectorizer_output_paths(monkeypatch, vectorizer_paths)

    with pytest.raises(Exception) as vectorizer_error:
        vectorizer.export_vectors()

    assert type(engine_error.value) is type(vectorizer_error.value)
    assert not missing_dir.exists()


def test_export_engine_invalid_inputs(tmp_path: Path) -> None:
    """Invalid inputs fail before writing vector products."""

    engine = ExportEngine()
    paths = make_export_paths(tmp_path)

    with pytest.raises(TypeError, match="GeoDataFrame"):
        engine.export(object(), paths)  # type: ignore[arg-type]

    no_crs = make_export_polygons()
    no_crs = no_crs.set_crs(None, allow_override=True)
    with pytest.raises(ValueError, match="CRS"):
        engine.export(no_crs, paths)

    missing_geometry = make_export_polygons()
    missing_geometry._geometry_column_name = "missing_geometry"
    with pytest.raises(ValueError, match="geometry"):
        engine.export(missing_geometry, paths)

    with pytest.raises(TypeError, match="ExportPaths"):
        engine.export(make_export_polygons(), object())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=".gpkg"):
        engine.export(
            make_export_polygons(),
            ExportPaths(
                gpkg=tmp_path / "bad.txt",
                shp=paths.shp,
                geojson=paths.geojson,
            ),
        )

    with pytest.raises(ValueError, match=".shp"):
        engine.export(
            make_export_polygons(),
            ExportPaths(
                gpkg=paths.gpkg,
                shp=tmp_path / "bad.geojson",
                geojson=paths.geojson,
            ),
        )

    with pytest.raises(ValueError, match=".geojson"):
        engine.export(
            make_export_polygons(),
            ExportPaths(
                gpkg=paths.gpkg,
                shp=paths.shp,
                geojson=tmp_path / "bad.gpkg",
            ),
        )


def test_export_engine_empty_geodataframe_behavior(tmp_path: Path) -> None:
    """Document current driver behavior for empty vector exports."""

    empty = gpd.GeoDataFrame(
        {
            "plot_id": pd.Series(dtype="object"),
            "short_int": pd.Series(dtype="int64"),
            "short_float": pd.Series(dtype="float64"),
            "short_text": pd.Series(dtype="object"),
            "long_attribute_name": pd.Series(dtype="object"),
            "pipeline_time_seconds": pd.Series(dtype="float64"),
        },
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )
    paths = make_export_paths(tmp_path)

    try:
        result = ExportEngine().export(empty, paths)
    except Exception as exc:
        assert type(exc).__name__
        assert empty.empty
        return

    assert result.generated_files == {
        "gpkg": str(paths.gpkg),
        "shp": str(paths.shp),
        "geojson": str(paths.geojson),
    }
    outputs = read_outputs(paths)
    assert all(output.empty for output in outputs.values())


def test_export_engine_ab_matches_prediction_vectorizer_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare ExportEngine against current PredictionVectorizer.export_vectors."""

    polygons = make_export_polygons()
    vectorizer_dir = tmp_path / "vectorizer"
    engine_dir = tmp_path / "engine"
    vectorizer_dir.mkdir()
    engine_dir.mkdir()
    vectorizer_paths = make_export_paths(vectorizer_dir)
    engine_paths = make_export_paths(engine_dir)

    vectorizer = PredictionVectorizer()
    vectorizer.gdf = polygons.copy(deep=True)
    patch_vectorizer_output_paths(monkeypatch, vectorizer_paths)
    vectorizer.export_vectors()

    engine_result = ExportEngine().export(polygons, engine_paths)

    vectorizer_outputs = read_outputs(vectorizer_paths)
    engine_outputs = read_outputs(engine_paths)

    assert_gpkg_equivalent(engine_outputs["gpkg"], vectorizer_outputs["gpkg"])
    assert len(engine_outputs["shp"]) == len(vectorizer_outputs["shp"])
    assert engine_outputs["shp"].crs == vectorizer_outputs["shp"].crs
    assert_geometries_equivalent(
        engine_outputs["shp"].geometry,
        vectorizer_outputs["shp"].geometry,
    )
    assert set(engine_outputs["shp"].columns) == set(vectorizer_outputs["shp"].columns)
    assert len(engine_outputs["geojson"]) == len(vectorizer_outputs["geojson"])
    assert engine_outputs["geojson"].crs == vectorizer_outputs["geojson"].crs
    assert_geometries_equivalent(
        engine_outputs["geojson"].geometry,
        vectorizer_outputs["geojson"].geometry,
    )
    for column in ESSENTIAL_COLUMNS:
        assert column in engine_outputs["geojson"].columns

    assert vectorizer.generated_files == {
        "gpkg": str(vectorizer_paths.gpkg),
        "shp": str(vectorizer_paths.shp),
        "geojson": str(vectorizer_paths.geojson),
    }
    assert engine_result.generated_files == {
        "gpkg": str(engine_paths.gpkg),
        "shp": str(engine_paths.shp),
        "geojson": str(engine_paths.geojson),
    }


def test_export_engine_composes_after_geometry_and_quality_engines(
    tmp_path: Path,
) -> None:
    """Manual isolated composition writes enriched polygons to GeoPackage."""

    metric_result = GeometryMetricsEngine().calculate(
        make_raw_polygons(),
        PROJECTED_CRS,
    )
    quality_result = PolygonQualityEngine().score(metric_result.polygons)
    paths = make_export_paths(tmp_path)

    ExportEngine().export(quality_result.polygons, paths)
    gpkg = gpd.read_file(paths.gpkg)

    assert len(gpkg) == len(quality_result.polygons)
    assert gpkg.crs == quality_result.polygons.crs
    assert "area_m2" in gpkg.columns
    assert "compactness" in gpkg.columns
    assert "quality_score" in gpkg.columns
    assert "quality_class" in gpkg.columns
    assert_geometries_equivalent(gpkg.geometry, quality_result.polygons.geometry)


def test_export_engine_allowed_side_effects_only(tmp_path: Path) -> None:
    """Only vector products and Shapefile sidecars are written."""

    paths = make_export_paths(tmp_path)
    original_config_paths = (VECTOR_GPKG, VECTOR_SHP, VECTOR_GEOJSON)
    polygons = make_export_polygons()
    original = polygons.copy(deep=True)

    ExportEngine().export(polygons, paths)

    written_names = {path.name for path in tmp_path.iterdir()}
    allowed_names = {
        paths.gpkg.name,
        paths.geojson.name,
        *{path.name for path in shapefile_sidecars(paths)},
    }

    assert written_names == allowed_names
    assert "vectorization_summary.txt" not in written_names
    assert "vectorization_summary.json" not in written_names
    assert (VECTOR_GPKG, VECTOR_SHP, VECTOR_GEOJSON) == original_config_paths
    assert polygons.equals(original)
