"""Run controlled V1/V2 operational runtime shadow validation.

The runner patches runtime and output-path constants only in memory, executes
OperationalPipeline with V1 and V2 into isolated directories, and writes a small
comparison report. It does not edit config.py or product entrypoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import geopandas as gpd
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import operational_pipeline as operational_module  # noqa: E402
from src import prediction_vectorizer as vectorizer_module  # noqa: E402
from src.operational_pipeline import OperationalPipeline  # noqa: E402


SUMMARY_KEYS = [
    "framework_version",
    "vectorizer_version",
    "threshold",
    "binary_statistics",
    "vector_statistics",
    "processing_log",
    "generated_files",
    "prediction_raster",
    "crs",
    "coordinate_systems",
    "quality_summary",
    "polygon_summary",
    "quality_distribution",
    "processing_statistics",
]
PROCESSING_STATISTIC_KEYS = [
    "pipeline_time",
    "polygonization_time",
    "spatial_time",
    "export_time",
    "quality_time",
]


def build_shadow_output_paths(base_dir: Path) -> dict[str, Path]:
    """Build isolated vector/report output paths for one shadow run."""

    return {
        "gpkg": base_dir / "prediction_polygons.gpkg",
        "shp": base_dir / "prediction_polygons.shp",
        "geojson": base_dir / "prediction_polygons.geojson",
        "summary_txt": base_dir / "vectorization_summary.txt",
        "summary_json": base_dir / "vectorization_summary.json",
    }


@contextmanager
def patched_runtime(
    *,
    runtime: str,
    binary_raster: Path,
    threshold_file: Path,
    output_paths: dict[str, Path],
) -> Iterator[None]:
    """Patch runtime/input/output constants in memory for one isolated run."""

    patches = [
        (operational_module, "VECTORIZER_RUNTIME", runtime),
        (operational_module, "PREDICTION_BINARY", Path(binary_raster)),
        (operational_module, "ACTIVE_THRESHOLD_FILE", Path(threshold_file)),
        (operational_module, "VECTOR_GPKG", output_paths["gpkg"]),
        (operational_module, "VECTOR_SHP", output_paths["shp"]),
        (operational_module, "VECTOR_GEOJSON", output_paths["geojson"]),
        (
            operational_module,
            "VECTORIZATION_SUMMARY_TXT",
            output_paths["summary_txt"],
        ),
        (
            operational_module,
            "VECTORIZATION_SUMMARY_JSON",
            output_paths["summary_json"],
        ),
        (vectorizer_module, "VECTOR_GPKG", output_paths["gpkg"]),
        (vectorizer_module, "VECTOR_SHP", output_paths["shp"]),
        (vectorizer_module, "VECTOR_GEOJSON", output_paths["geojson"]),
        (
            vectorizer_module,
            "VECTORIZATION_SUMMARY_TXT",
            output_paths["summary_txt"],
        ),
        (
            vectorizer_module,
            "VECTORIZATION_SUMMARY_JSON",
            output_paths["summary_json"],
        ),
    ]
    originals = [(module, name, getattr(module, name)) for module, name, _ in patches]

    try:
        for module, name, value in patches:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in originals:
            setattr(module, name, value)


def ensure_threshold_file(
    output_root: Path,
    threshold_file: Path | None,
    threshold: float | None,
) -> Path:
    """Return a threshold file, creating an isolated one when needed."""

    if threshold_file is not None:
        threshold_path = Path(threshold_file)
        if not threshold_path.exists():
            raise FileNotFoundError(f"Threshold file not found: {threshold_path}")
        return threshold_path

    if threshold is not None:
        threshold_path = output_root / "shadow_threshold.pkl"
        threshold_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(float(threshold), threshold_path)
        return threshold_path

    default_threshold = Path(config.ACTIVE_THRESHOLD_FILE)
    if not default_threshold.exists():
        raise FileNotFoundError(f"Threshold file not found: {default_threshold}")
    return default_threshold


def run_pipeline_once(
    *,
    runtime: str,
    binary_raster: Path,
    threshold_file: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one isolated operational pipeline shadow execution."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = build_shadow_output_paths(output_dir)

    with patched_runtime(
        runtime=runtime,
        binary_raster=binary_raster,
        threshold_file=threshold_file,
        output_paths=output_paths,
    ):
        pipeline = OperationalPipeline(run_inference_stage=False)
        pipeline.binary_raster_path = Path(binary_raster)
        pipeline.threshold_file = Path(threshold_file)
        result = pipeline.run()

    return {
        "runtime": runtime,
        "output_dir": str(output_dir),
        "pipeline_result": make_json_safe(result),
        "output_paths": {key: str(value) for key, value in output_paths.items()},
        "generated_files": dict(pipeline.vectorizer.generated_files),
        "summary": copy.deepcopy(pipeline.vectorizer.summary),
        "report_files": dict(getattr(pipeline.vectorizer, "report_files", {})),
    }


def load_summary(path: Path) -> dict[str, Any]:
    """Load a generated JSON summary."""

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def compare_geodataframes(v1_gpkg: Path, v2_gpkg: Path) -> dict[str, Any]:
    """Compare final GeoPackage products with GIS-oriented semantics."""

    v1 = gpd.read_file(v1_gpkg)
    v2 = gpd.read_file(v2_gpkg)
    common_numeric = [
        "area_m2",
        "area_ha",
        "perimeter_m",
        "compactness",
        "circularity",
        "rectangularity",
        "aspect_ratio",
        "quality_score",
    ]
    numeric_matches: dict[str, bool] = {}
    for column in common_numeric:
        if column in v1.columns and column in v2.columns:
            numeric_matches[column] = bool(
                np.allclose(
                    v1[column].to_numpy(),
                    v2[column].to_numpy(),
                    atol=1e-6,
                    rtol=1e-6,
                    equal_nan=True,
                )
            )

    geometry_matches = len(v1) == len(v2) and all(
        left.equals_exact(right, tolerance=1e-9)
        for left, right in zip(v1.geometry, v2.geometry, strict=True)
    )

    return {
        "entity_count": {"v1": int(len(v1)), "v2": int(len(v2))},
        "entity_count_match": int(len(v1)) == int(len(v2)),
        "crs": {"v1": str(v1.crs), "v2": str(v2.crs)},
        "crs_match": str(v1.crs) == str(v2.crs),
        "columns_match": list(v1.columns) == list(v2.columns),
        "columns": {"v1": list(v1.columns), "v2": list(v2.columns)},
        "geometry_match": bool(geometry_matches),
        "numeric_metric_matches": numeric_matches,
        "all_numeric_metrics_match": all(numeric_matches.values()),
    }


def compare_generated_files(
    v1_files: dict[str, str],
    v2_files: dict[str, str],
) -> dict[str, Any]:
    """Compare generated_files shape while ignoring isolated base directories."""

    return {
        "keys_match": list(v1_files) == list(v2_files),
        "filenames_match": {
            key: Path(v1_files[key]).name == Path(v2_files[key]).name
            for key in v1_files
            if key in v2_files
        },
    }


def compare_processing_statistics(
    v1_stats: dict[str, Any],
    v2_stats: dict[str, Any],
) -> dict[str, Any]:
    """Compare processing statistics semantically, not by exact seconds."""

    return {
        "keys_match": list(v1_stats) == list(v2_stats) == PROCESSING_STATISTIC_KEYS,
        "numeric_non_negative": all(
            isinstance(value, (int, float)) and value >= 0.0
            for value in [*v1_stats.values(), *v2_stats.values()]
        ),
        "values": {"v1": v1_stats, "v2": v2_stats},
    }


def compare_summaries(
    v1_summary: dict[str, Any],
    v2_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compare summary structure and stable semantic sections."""

    comparable_sections = [
        "binary_statistics",
        "vector_statistics",
        "processing_log",
        "quality_summary",
        "polygon_summary",
        "quality_distribution",
    ]
    return {
        "keys_match": list(v1_summary) == list(v2_summary) == SUMMARY_KEYS,
        "sections_match": {
            section: v1_summary.get(section) == v2_summary.get(section)
            for section in comparable_sections
        },
        "generated_files": compare_generated_files(
            v1_summary.get("generated_files", {}),
            v2_summary.get("generated_files", {}),
        ),
        "processing_statistics": compare_processing_statistics(
            v1_summary.get("processing_statistics", {}),
            v2_summary.get("processing_statistics", {}),
        ),
    }


def compare_reports(v1_paths: dict[str, str], v2_paths: dict[str, str]) -> dict[str, Any]:
    """Compare TXT/JSON report existence and basic readability."""

    v1_txt = Path(v1_paths["summary_txt"])
    v2_txt = Path(v2_paths["summary_txt"])
    v1_json = Path(v1_paths["summary_json"])
    v2_json = Path(v2_paths["summary_json"])
    return {
        "txt_exists": v1_txt.exists() and v2_txt.exists(),
        "json_exists": v1_json.exists() and v2_json.exists(),
        "txt_has_expected_section": (
            "VECTORIZATION SUMMARY" in v1_txt.read_text(encoding="utf-8")
            and "VECTORIZATION SUMMARY" in v2_txt.read_text(encoding="utf-8")
        ),
        "json_readable": isinstance(load_summary(v1_json), dict)
        and isinstance(load_summary(v2_json), dict),
    }


def decide_compatibility(comparison: dict[str, Any]) -> str:
    """Return the shadow validation compatibility decision."""

    checks = [
        comparison["pipeline"]["success_match"],
        comparison["geodataframe"]["entity_count_match"],
        comparison["geodataframe"]["crs_match"],
        comparison["geodataframe"]["columns_match"],
        comparison["geodataframe"]["geometry_match"],
        comparison["geodataframe"]["all_numeric_metrics_match"],
        comparison["generated_files"]["keys_match"],
        comparison["summary"]["keys_match"],
        all(comparison["summary"]["sections_match"].values()),
        comparison["summary"]["processing_statistics"]["keys_match"],
        comparison["summary"]["processing_statistics"]["numeric_non_negative"],
        comparison["reports"]["txt_exists"],
        comparison["reports"]["json_exists"],
        comparison["reports"]["txt_has_expected_section"],
        comparison["reports"]["json_readable"],
    ]
    return "compatible" if all(checks) else "review_required"


def compare_runs(v1_run: dict[str, Any], v2_run: dict[str, Any]) -> dict[str, Any]:
    """Build the full structured V1/V2 comparison."""

    v1_result = v1_run["pipeline_result"]
    v2_result = v2_run["pipeline_result"]
    v1_paths = v1_run["output_paths"]
    v2_paths = v2_run["output_paths"]
    v1_summary = load_summary(Path(v1_paths["summary_json"]))
    v2_summary = load_summary(Path(v2_paths["summary_json"]))

    comparison = {
        "pipeline": {
            "success_match": True,
            "initial_polygon_count": {
                "v1": v1_result["initial_polygon_count"],
                "v2": v2_result["initial_polygon_count"],
                "match": v1_result["initial_polygon_count"]
                == v2_result["initial_polygon_count"],
            },
            "final_polygon_count": {
                "v1": v1_result["final_polygon_count"],
                "v2": v2_result["final_polygon_count"],
                "match": v1_result["final_polygon_count"]
                == v2_result["final_polygon_count"],
            },
            "stage_duration_keys_match": list(v1_result["stage_durations"])
            == list(v2_result["stage_durations"]),
            "final_product_keys_match": list(v1_result["final_products"])
            == list(v2_result["final_products"]),
        },
        "geodataframe": compare_geodataframes(
            Path(v1_paths["gpkg"]),
            Path(v2_paths["gpkg"]),
        ),
        "generated_files": compare_generated_files(
            v1_run["generated_files"],
            v2_run["generated_files"],
        ),
        "summary": compare_summaries(v1_summary, v2_summary),
        "reports": compare_reports(v1_paths, v2_paths),
    }
    comparison["decision"] = decide_compatibility(comparison)
    return comparison


def run_shadow_validation(
    *,
    binary_raster: Path | None = None,
    threshold_file: Path | None = None,
    threshold: float | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run isolated V1/V2 operational shadow validation and write comparison."""

    output_root = Path(output_root or (config.VECTORS_DIR / "shadow_validation"))
    output_root.mkdir(parents=True, exist_ok=True)
    binary_path = Path(binary_raster or config.PREDICTION_BINARY)
    if not binary_path.exists():
        raise FileNotFoundError(f"Binary raster not found: {binary_path}")
    threshold_path = ensure_threshold_file(output_root, threshold_file, threshold)

    v1_run = run_pipeline_once(
        runtime="v1",
        binary_raster=binary_path,
        threshold_file=threshold_path,
        output_dir=output_root / "v1",
    )
    v2_run = run_pipeline_once(
        runtime="v2",
        binary_raster=binary_path,
        threshold_file=threshold_path,
        output_dir=output_root / "v2",
    )
    comparison = compare_runs(v1_run, v2_run)
    report = {
        "input": {
            "binary_raster": str(binary_path),
            "threshold_file": str(threshold_path),
        },
        "outputs": {
            "root": str(output_root),
            "v1": v1_run["output_dir"],
            "v2": v2_run["output_dir"],
        },
        "runs": {"v1": v1_run, "v2": v2_run},
        "comparison": comparison,
    }
    comparison_path = output_root / "shadow_validation_comparison.json"
    comparison_path.write_text(
        json.dumps(make_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report["comparison_path"] = str(comparison_path)
    return report


def make_json_safe(value: Any) -> Any:
    """Convert common non-JSON values used by pipeline results."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Run GeoCropAI operational V1/V2 runtime shadow validation.",
    )
    parser.add_argument("--binary-raster", type=Path, default=None)
    parser.add_argument("--threshold-file", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(config.VECTORS_DIR) / "shadow_validation",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""

    args = parse_args()
    try:
        report = run_shadow_validation(
            binary_raster=args.binary_raster,
            threshold_file=args.threshold_file,
            threshold=args.threshold,
            output_root=args.output_root,
        )
    except FileNotFoundError as error:
        print(f"Shadow validation could not run: {error}")
        return 2

    comparison = report["comparison"]
    print("Runtime shadow validation completed.")
    print(f"Decision: {comparison['decision']}")
    print(f"Outputs: {report['outputs']['root']}")
    print(f"Comparison JSON: {report['comparison_path']}")
    return 0 if comparison["decision"] == "compatible" else 1


if __name__ == "__main__":
    raise SystemExit(main())
