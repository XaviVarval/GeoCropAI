"""Provisional WorldView-3 TOA-reflectance similarity map from an IMD/TIFF.

The output is a leaf-spectrum similarity screen, never a Cannabis probability
or a validated satellite detection. Maxar 2018v0 public GAIN/OFFSET values are
used provisionally; confirm the calibration version with the imagery provider
before scientific or operational use.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestClassifier

from experiments.spectral.wv3_matros_similarity import (
    DATASET_OUT,
    WV3_VNIR_BANDS,
    _spectral_angles,
    _wv3_multi8_band_order,
)

GAIN_OFFSET_2018V0 = {
    "Coastal": (0.938, -13.099),
    "Blue": (0.946, -9.409),
    "Green": (0.958, -7.771),
    "Yellow": (0.979, -5.489),
    "Red": (0.969, -4.579),
    "RedEdge": (1.027, -5.552),
    "NIR1": (0.977, -6.508),
    "NIR2": (1.007, -3.699),
}
ESUN_THUILLIER_2003 = {
    "Coastal": 1757.890,
    "Blue": 2004.610,
    "Green": 1830.180,
    "Yellow": 1712.070,
    "Red": 1535.330,
    "RedEdge": 1348.080,
    "NIR1": 1055.940,
    "NIR2": 858.770,
}
IMD_GROUP_BY_BAND = {
    "Coastal": "BAND_C",
    "Blue": "BAND_B",
    "Green": "BAND_G",
    "Yellow": "BAND_Y",
    "Red": "BAND_R",
    "RedEdge": "BAND_RE",
    "NIR1": "BAND_N",
    "NIR2": "BAND_N2",
}
TIFF_BAND_LIST = (6, 2, 3, 7, 4, 8, 5, 9)
MAXAR_CALIBRATION_URL = "https://apollomapping.com/image_downloads/Maxar_AbsRadCalDataSheet2018v0.pdf"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_value(text: str, key: str) -> str:
    match = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*([^;\r\n]+)\s*;?\s*$", text)
    if not match:
        raise ValueError(f"WV-3 IMD is missing {key}")
    return match.group(1).strip().strip('"')


def parse_wv3_imd(path: Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if _metadata_value(text, "satId") != "WV03":
        raise ValueError("Sidecar does not identify the WV-3 satellite")
    if _metadata_value(text, "bandId") != "Multi":
        raise ValueError("Sidecar is not a WV-3 multispectral product")
    if _metadata_value(text, "radiometricLevel") != "Corrected":
        raise ValueError("Expected a relative-radiometrically corrected product")
    acquired = datetime.fromisoformat(_metadata_value(text, "firstLineTime").replace("Z", "+00:00"))
    sun_elevation = float(_metadata_value(text, "meanSunEl"))
    if not 0.0 < sun_elevation < 90.0:
        raise ValueError("IMD meanSunEl must be between 0 and 90 degrees")

    band_parameters: dict[str, dict[str, float]] = {}
    pattern = re.compile(r"BEGIN_GROUP\s*=\s*(BAND_[A-Z0-9]+)(.*?)END_GROUP\s*=\s*\1", re.S)
    groups = {match.group(1): match.group(2) for match in pattern.finditer(text)}
    for band, group_name in IMD_GROUP_BY_BAND.items():
        if group_name not in groups:
            raise ValueError(f"WV-3 IMD is missing {group_name}")
        body = groups[group_name]
        values: dict[str, float] = {}
        for key in ("absCalFactor", "effectiveBandwidth"):
            match = re.search(rf"(?m)^\s*{key}\s*=\s*([0-9.eE+-]+)\s*;?\s*$", body)
            if not match:
                raise ValueError(f"WV-3 IMD {group_name} is missing {key}")
            values[key] = float(match.group(1))
        if values["absCalFactor"] <= 0 or values["effectiveBandwidth"] <= 0:
            raise ValueError(f"WV-3 IMD {group_name} has nonpositive calibration factors")
        band_parameters[band] = values
    return {
        "satellite": "WV03",
        "band_id": "Multi",
        "radiometric_level": "Corrected",
        "acquisition_time": acquired.isoformat(),
        "acquisition_date": acquired.date().isoformat(),
        "mean_sun_elevation_degrees": sun_elevation,
        "band_parameters": band_parameters,
    }


def earth_sun_distance_au(acquisition_date: date) -> float:
    """Approximate Earth-Sun distance in AU using the NOAA day-of-year series."""
    day_angle = 2.0 * np.pi * (acquisition_date.timetuple().tm_yday - 1) / 365.0
    return float(1.00014 - 0.01671 * np.cos(day_angle) - 0.00014 * np.cos(2.0 * day_angle))


def dn_to_toa_reflectance(
    dn: np.ndarray | float,
    *,
    abs_cal_factor: float,
    effective_bandwidth: float,
    gain: float,
    offset: float,
    esun: float,
    earth_sun_distance: float,
    sun_elevation_degrees: float,
) -> np.ndarray:
    """Convert WV-3 DN to top-of-atmosphere reflectance per Maxar formulas."""
    params = (abs_cal_factor, effective_bandwidth, esun, earth_sun_distance)
    if not np.isfinite(params).all() or min(params) <= 0:
        raise ValueError("Calibration factors, irradiance, and Earth-Sun distance must be positive")
    if not np.isfinite(gain) or not np.isfinite(offset) or not 0.0 < sun_elevation_degrees < 90.0:
        raise ValueError("Gain, offset, and solar elevation are invalid")
    radiance = gain * np.asarray(dn, dtype=np.float64) * (abs_cal_factor / effective_bandwidth) + offset
    cosine_solar_zenith = np.sin(np.deg2rad(sun_elevation_degrees))
    return radiance * (earth_sun_distance**2) * np.pi / (esun * cosine_solar_zenith)


def _read_template(dataset_path: Path) -> tuple[np.ndarray, float, dict[str, Any]]:
    frame = pd.read_csv(dataset_path)
    positive = frame.loc[frame["is_cannabis"].eq(1), list(WV3_VNIR_BANDS)].to_numpy(dtype=np.float64)
    norms = np.linalg.norm(positive, axis=1)
    if len(positive) < 3 or not np.isfinite(positive).all() or np.any(norms == 0.0):
        raise ValueError("The WV-3 leaf reference dataset has invalid Cannabis spectra")
    template = np.median(positive, axis=0)
    loo_angles = []
    for index, values in enumerate(positive):
        loo_template = np.median(np.delete(positive, index, axis=0), axis=0)
        loo_angles.append(float(_spectral_angles(values[None, :], loo_template)[0]))
    threshold = float(np.quantile(np.asarray(loo_angles), 0.95))
    return template, threshold, {
        "positive_plant_groups": int(len(positive)),
        "template_method": "componentwise median of Matros plant-group reflectance vectors",
        "threshold_method": "q95 of leave-one-plant-group-out Cannabis spectral angles",
        "threshold_degrees": threshold,
        "dataset_sha256": sha256_file(dataset_path),
    }


def _fit_cross_study_classifier(dataset_path: Path) -> RandomForestClassifier:
    """Fit a research-only source-confounded pixel score model."""
    frame = pd.read_csv(dataset_path)
    features = frame[list(WV3_VNIR_BANDS)].to_numpy(dtype=np.float64)
    labels = frame["is_cannabis"].to_numpy(dtype=np.uint8)
    if len(features) != 553 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected the audited 553-row WV-3 leaf dataset with both labels")
    classifier = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    classifier.fit(features, labels)
    return classifier


def _load_geocrop_wv3_model(model_path: Path | None, dataset_path: Path):
    """Load GeoCrop's saved model, or use the isolated research fallback."""
    if model_path is None:
        return _fit_cross_study_classifier(dataset_path)
    from src.models.registry import load_model

    model = load_model(model_path)
    if list(getattr(model, "feature_names", [])) != list(WV3_VNIR_BANDS):
        raise ValueError("El modelo debe esperar las ocho features WV-3 VNIR en su orden canónico")
    if getattr(model, "classification_mode", "binary") != "binary":
        raise ValueError("El demostrador WV-3 requiere un modelo binario")
    return model


def create_scene_similarity_map(
    raster_path: Path,
    imd_path: Path,
    output_dir: Path,
    dataset_path: Path = DATASET_OUT,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Write a GeoCrop-compatible TOA stack and exploratory score GeoTIFFs."""
    raster_path = Path(raster_path)
    imd_path = Path(imd_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing scene-screen output: {output_dir}")
    if raster_path.stem.split("-")[-1].split("_R")[0] not in imd_path.stem:
        raise ValueError("The TIFF and IMD product identifiers do not match")
    imd = parse_wv3_imd(imd_path)
    template, threshold, reference = _read_template(dataset_path)
    classifier = _load_geocrop_wv3_model(model_path, dataset_path)
    distance = earth_sun_distance_au(date.fromisoformat(imd["acquisition_date"]))
    toa_path = output_dir / "wv3_toa_reflectance_for_geocrop.tif"
    angle_path = output_dir / "wv3_matros_angle_toa_reflectance.tif"
    mask_path = output_dir / "wv3_matros_similarity_screen.tif"
    score_path = output_dir / "wv3_cross_study_classifier_score.tif"
    classifier_mask_path = output_dir / "wv3_cross_study_classifier_screen.tif"
    angle_sum = 0.0
    valid_pixels = 0
    similarity_pixels = 0
    classifier_positive_pixels = 0

    with rasterio.open(raster_path) as source:
        _wv3_multi8_band_order(source)
        output_dir.mkdir(parents=True, exist_ok=False)
        toa_profile = source.profile.copy()
        toa_profile.update(count=8, dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
        angle_profile = source.profile.copy()
        angle_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
        mask_profile = source.profile.copy()
        mask_profile.update(count=1, dtype="uint8", nodata=0, compress="deflate", predictor=1)
        score_profile = source.profile.copy()
        score_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
        classifier_mask_profile = source.profile.copy()
        classifier_mask_profile.update(count=1, dtype="uint8", nodata=0, compress="deflate", predictor=1)
        for profile in (toa_profile, angle_profile, mask_profile, score_profile, classifier_mask_profile):
            if not profile.get("tiled", False):
                profile.pop("blockxsize", None)
                profile.pop("blockysize", None)
        with rasterio.open(toa_path, "w", **toa_profile) as toa_dst, rasterio.open(
            angle_path, "w", **angle_profile
        ) as angle_dst, rasterio.open(
            mask_path, "w", **mask_profile
        ) as mask_dst, rasterio.open(score_path, "w", **score_profile) as score_dst, rasterio.open(
            classifier_mask_path, "w", **classifier_mask_profile
        ) as classifier_mask_dst:
            for index, feature_name in enumerate(WV3_VNIR_BANDS, start=1):
                toa_dst.set_band_description(index, feature_name)
            toa_dst.update_tags(
                radiometric_conversion="DN to top-of-atmosphere reflectance",
                feature_names=",".join(WV3_VNIR_BANDS),
                feature_contract="research_wv3_vnir8_unvalidated",
                calibration_version="Maxar public 2018v0; applicability to this 2020 collection unconfirmed",
                atmospheric_correction="none",
                nodata_semantics="-9999 for source zero/background pixels",
            )
            angle_dst.set_band_description(1, "Matros_leaf_reference_angle_degrees")
            mask_dst.set_band_description(1, "leaf_spectral_similarity_screen_not_detection")
            score_dst.set_band_description(1, "cross_study_classifier_score_not_probability")
            classifier_mask_dst.set_band_description(1, "cross_study_score_ge_0_5_not_detection")
            calibration_tags = {
                "radiometric_conversion": "DN to top-of-atmosphere reflectance",
                "gain_offset_version": "Maxar public 2018v0; applicability to this 2020 collection unconfirmed",
                "solar_irradiance": "Maxar Thuillier 2003 band-averaged values",
                "atmospheric_correction": "none; TOA reflectance still includes atmospheric/topographic/BRDF effects",
                "interpretation": "cross-study leaf score screen; not a validated Cannabis detection",
                "source_imd_sha256": sha256_file(imd_path),
                "source_raster_sha256": sha256_file(raster_path),
                "reference_dataset_sha256": reference["dataset_sha256"],
            }
            angle_dst.update_tags(**calibration_tags)
            mask_dst.update_tags(
                **calibration_tags,
                threshold_degrees=f"{threshold:.8f}",
                threshold_source="Matros positive leave-one-plant-group-out q95; exploratory leaf threshold",
                output_semantics="1 means angle is within threshold; it is not a predicted class probability",
            )
            score_dst.update_tags(
                **calibration_tags,
                model=str(getattr(classifier, "model_type", type(classifier).__name__)),
                model_training=("GeoCrop train_model artifact" if model_path is not None
                                else "direct RandomForestClassifier on all 553 leaf groups"),
                score_semantics="uncalibrated cross-study class score; not a real-world probability",
                class_source_confounded="true",
            )
            classifier_mask_dst.update_tags(
                **calibration_tags,
                threshold="0.5",
                model=str(getattr(classifier, "model_type", type(classifier).__name__)),
                output_semantics="1 means cross-study score >= 0.5; not a Cannabis detection",
                class_source_confounded="true",
            )
            for _, window in source.block_windows(1):
                dn = source.read(window=window).astype(np.float64, copy=False)
                toa = np.empty_like(dn, dtype=np.float64)
                for band_index, band_label in enumerate((
                    "Coastal", "Blue", "Green", "Yellow", "Red", "RedEdge", "NIR1", "NIR2"
                )):
                    params = imd["band_parameters"][band_label]
                    gain, offset = GAIN_OFFSET_2018V0[band_label]
                    toa[band_index] = dn_to_toa_reflectance(
                        dn[band_index],
                        abs_cal_factor=params["absCalFactor"],
                        effective_bandwidth=params["effectiveBandwidth"],
                        gain=gain,
                        offset=offset,
                        esun=ESUN_THUILLIER_2003[band_label],
                        earth_sun_distance=distance,
                        sun_elevation_degrees=imd["mean_sun_elevation_degrees"],
                    )
                vectors = np.moveaxis(toa, 0, -1).reshape(-1, 8)
                original_dn = np.moveaxis(dn, 0, -1).reshape(-1, 8)
                valid = np.isfinite(vectors).all(axis=1) & np.any(original_dn != 0, axis=1)
                height, width = int(window.height), int(window.width)
                toa_output = toa.astype("float32", copy=True)
                toa_output[:, ~valid.reshape(height, width)] = -9999.0
                toa_dst.write(toa_output, window=window)
                angles = np.full(len(vectors), -9999.0, dtype=np.float32)
                if valid.any():
                    angles[valid] = _spectral_angles(vectors[valid], template).astype(np.float32)
                mask = np.zeros(len(vectors), dtype=np.uint8)
                mask[valid] = (angles[valid] <= threshold).astype(np.uint8)
                classifier_scores = np.full(len(vectors), -9999.0, dtype=np.float32)
                classifier_screen = np.zeros(len(vectors), dtype=np.uint8)
                if valid.any():
                    scores = np.asarray(classifier.predict_proba(vectors[valid]))
                    if scores.ndim == 2:
                        scores = scores[:, 1]
                    scores = scores.reshape(-1).astype(np.float32)
                    classifier_scores[valid] = scores
                    classifier_screen[valid] = (scores >= 0.5).astype(np.uint8)
                valid_pixels += int(valid.sum())
                similarity_pixels += int(mask.sum())
                classifier_positive_pixels += int(classifier_screen.sum())
                angle_sum += float(angles[valid].sum(dtype=np.float64))
                angle_dst.write(angles.reshape(height, width), 1, window=window)
                mask_dst.write(mask.reshape(height, width), 1, window=window)
                score_dst.write(classifier_scores.reshape(height, width), 1, window=window)
                classifier_mask_dst.write(classifier_screen.reshape(height, width), 1, window=window)

    if valid_pixels == 0:
        raise ValueError("The WV-3 raster contains no valid nonzero pixels")
    result = {
        "status": "exploratory_unverified_scene_leaf_similarity_not_detection",
        "sensor_contract": "WV-3 VNIR Multi-8",
        "input": {
            "raster_path": str(raster_path),
            "raster_sha256": sha256_file(raster_path),
            "imd_path": str(imd_path),
            "imd_sha256": sha256_file(imd_path),
            **imd,
        },
        "radiometry": {
            "radiance_equation": "L = GAIN * DN * (absCalFactor / effectiveBandwidth) + OFFSET",
            "toa_equation": "rho = L * d^2 * pi / (ESUN * sin(meanSunElevation))",
            "gain_offset_version": "Maxar public 2018v0; applicability to 2020 collection unconfirmed",
            "solar_irradiance_source": "Maxar Thuillier 2003 band-averaged values",
            "earth_sun_distance_au": distance,
            "surface_reflectance": False,
            "atmospheric_correction": False,
        },
        "reference": reference,
        "model": {
            "origin": "GeoCrop train_model" if model_path is not None else "isolated research RandomForest fallback",
            "path": Path(model_path).name if model_path is not None else None,
            "sha256": sha256_file(Path(model_path)) if model_path is not None else None,
            "feature_names": list(WV3_VNIR_BANDS),
            "class_names": list(getattr(classifier, "class_names", [])),
            "class_id_to_name": {
                "0": "Otras especies (Montesinho)",
                "1": "Cannabis sativa (Matros)",
            },
            "class_source_confounded": True,
            "score_is_calibrated_probability": False,
        },
        "threshold_degrees": threshold,
        "valid_pixel_count": valid_pixels,
        "similarity_screen_pixel_count": similarity_pixels,
        "similarity_screen_fraction_of_valid_pixels": similarity_pixels / valid_pixels,
        "cross_study_classifier_screen_pixel_count": classifier_positive_pixels,
        "cross_study_classifier_screen_fraction_of_valid_pixels": classifier_positive_pixels / valid_pixels,
        "mean_angle_degrees": angle_sum / valid_pixels,
        "classifier_diagnostic": {
            "model": "RandomForestClassifier; 300 trees; trained on all leaf groups",
            "threshold": 0.5,
            "score_is_calibrated_probability": False,
            "valid_for_operational_cannabis_detection": False,
            "reason": "all positive rows are Matros and all negative rows are Montesinho",
        },
        "outputs": {
            "toa_reflectance_stack": {"path": toa_path.name, "sha256": sha256_file(toa_path)},
            "angle_raster": {"path": angle_path.name, "sha256": sha256_file(angle_path)},
            "similarity_screen": {"path": mask_path.name, "sha256": sha256_file(mask_path)},
            "cross_study_score": {"path": score_path.name, "sha256": sha256_file(score_path)},
            "cross_study_screen": {"path": classifier_mask_path.name, "sha256": sha256_file(classifier_mask_path)},
        },
        "limitations": [
            "Gain/offset values are the public 2018v0 release; confirm with the provider for this 2020 collection.",
            "The output is top-of-atmosphere reflectance, not surface reflectance.",
            "The Matros template comes from industrial-hemp leaf reflectance; it is not a canopy model and does not identify legal/illegal status.",
            "The local image has not been independently confirmed as Cannabis and no ground-truth polygons were used.",
            "The binary raster marks spectral-angle similarity only; it is not a validated detection or probability.",
            "Training positives all come from Matros and negatives all come from Montesinho, so source and label are confounded.",
            "The cross-study classifier score is not a calibrated probability or validated detection.",
        ],
        "calibration_reference": MAXAR_CALIBRATION_URL,
    }
    (output_dir / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster", required=True, type=Path)
    parser.add_argument("--imd", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET_OUT)
    parser.add_argument("--model", type=Path, help="Optional GeoCrop .pkl trained with the eight WV-3 features")
    args = parser.parse_args()
    result = create_scene_similarity_map(args.raster, args.imd, args.output_dir, args.dataset, args.model)
    print(json.dumps({
        "status": result["status"],
        "valid_pixel_count": result["valid_pixel_count"],
        "similarity_screen_pixel_count": result["similarity_screen_pixel_count"],
        "similarity_screen_fraction_of_valid_pixels": result["similarity_screen_fraction_of_valid_pixels"],
        "cross_study_classifier_screen_pixel_count": result["cross_study_classifier_screen_pixel_count"],
        "cross_study_classifier_screen_fraction_of_valid_pixels": result["cross_study_classifier_screen_fraction_of_valid_pixels"],
        "outputs": result["outputs"],
        "manifest": str(args.output_dir / "manifest.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
