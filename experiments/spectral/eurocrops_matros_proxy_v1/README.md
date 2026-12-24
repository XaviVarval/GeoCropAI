# EuroCrops + Matros proxy for GeoCropAI

This isolated research package provides an upload-ready, spatially grouped
training dataset and an optional Matros spectral-similarity feature. It is an
**European industrial hemp proxy**, not a validated detector of Chilean
Cannabis sativa or illegal plantations.

## Dataset files

- `train_sentinel2_7b.csv`: 295 development parcels, 59 hemp and 236 selected
  controls. Target: `is_hemp`; predictors: `B2`, `B3`, `B4`, `B5`, `B8`, `B11`,
  `B12`; validation grouping: `spatial_group`.
- `train_sentinel2_matros_8b.csv`: same rows plus `matros_angle_deg`, the
  spectral angle to a fixed Matros plant-median reference simulated using the
  repository's versioned Sentinel-2A response functions.
- `manifest.json`: source hashes, data recipe, contract IDs, benchmark protocol
  and caveats.

The two files contain only the `train` split. The other 2,105 rows are excluded
because the previous temporal and external tests have already been consumed in
exploratory work. Metadata such as crop identity, campaign year, and area is
not included as a predictor. The spatial group is a stable opaque identifier
for a 20 km grid cell in EPSG:3035.

## Build and reproduce

From the GeoCropAI repository root, using the project Python environment:

```powershell
.\.venv\Scripts\python.exe experiments/spectral/eurocrops_matros_proxy_v1/run_experiment.py
```

The command validates row counts, labels, reflectance ranges, spatial joins,
and input files, then regenerates both CSVs, their SHA-256 values, and a
repeated five-fold spatial cross-validation comparison. Fixed Random Forest,
XGBoost, and LightGBM baselines are compared with and without the Matros angle.
The evaluation uses the development cohort only; it is not an independent
test result.

## Current benchmark snapshot

Repeated five-fold spatial CV on the 295 development parcels (three fixed
seeds; mean ± standard deviation across the three out-of-fold runs):

| Model and features | Average Precision | ROC-AUC | Balanced accuracy at 0.5 | Brier |
| --- | ---: | ---: | ---: | ---: |
| XGBoost, seven Sentinel-2 bands | 0.562 ± 0.017 | 0.745 | 0.673 | 0.128 |
| XGBoost, seven bands + Matros angle | 0.517 ± 0.015 | 0.734 | 0.626 | 0.136 |
| Random Forest, seven Sentinel-2 bands | 0.551 ± 0.017 | 0.741 | 0.655 | 0.134 |
| Random Forest, seven bands + Matros angle | 0.531 ± 0.015 | 0.744 | 0.638 | 0.135 |

The Matros angle lowered Average Precision in both tested algorithms. It stays
available only as an optional experiment. These scores describe separation of
European administrative hemp labels from selected agricultural controls in
this small development set; they do not estimate Chilean Cannabis detection
performance. The benchmark is stored in full in `manifest.json`.

## Use in GeoCrop Studio

1. Create a separate project named, for example, `EuroCrops hemp proxy`.
2. Upload one of the CSVs. Studio detects `is_hemp` as the target and
   `spatial_group` as the validation group; rows from one 20 km block remain
   together. The group key is excluded from predictors. Mixed labels are valid
   for `spatial_group` during the holdout, threshold reservation, and automatic
   hyperparameter search; `polygon_id` keeps its single-label validation.
3. Train XGBoost first as the research candidate. Use Average Precision as the
   tuning metric if automatic tuning is enabled; keep an untouched local
   region/scene for later evaluation once suitable labels exist.
4. For both dataset extraction and prediction stack export, select the same
   profile in the GEE profile menu:
   - `Proxy EuroCrops cáñamo · Sentinel-2 · 7 bandas` for the 7-band CSV.
   - `Proxy + ángulo Matros · 8 variables (experimental)` for the 8-band CSV.
5. Use the same reference year, cloud filter, and scale as appropriate. The
   research profile uses one June 1–October 1 Sentinel-2 SR composite, SCL
   masking, and reflectance scaled to approximately 0–1. The stack exports the
   exact feature names the model expects, including the Matros angle only for
   the 8-band contract.
6. Import the exported TIFF into the same project and run prediction with the
   trained model. GeoCrop checks feature names against the model before
   inference.

## Scientific interpretation

The Matros spectra are leaf-level measurements. The EuroCrops variables are
parcel-average Sentinel-2 canopy reflectance. The Matros angle is therefore an
exploratory proxy feature, not a direct harmonized observation or a cannabis
label. The current controlled benchmark decides whether it improves ranking;
the feature remains optional even if a threshold-specific metric increases.
The Montesinho non-Cannabis library is not used as supervised negatives because
its study and measurement setup are confounded with the Matros Cannabis source.

No result from this package establishes a Chilean illegal-plantation detector.
That requires dated local positive and negative reference parcels, compatible
surface reflectance, sensor-specific validation, and a protected independent
site or acquisition holdout.
