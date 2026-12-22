"""Offline contract tests for the optional Sentinel-1 GEE profile."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.data import gee_common, gee_studio


LEGACY = "cerezo_sentinel2_50_v1"
RADAR = "cerezo_sentinel2_sentinel1_60_v1"
SEASONS = ("inv", "pre", "flor", "ver", "oto")
OPTICAL = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
INDICES = ("NDVI", "NDRE", "EVI")


def expected_names(suffix, radar=False):
    return (
        [f"{band}_{season}{suffix}" for season in SEASONS for band in OPTICAL]
        + [f"{band}_{season}{suffix}" for season in SEASONS for band in INDICES]
        + ([f"{band}_{season}{suffix}" for season in SEASONS for band in ("VV", "VH")] if radar else [])
    )


class FakeImage:
    def __init__(self, names, values=None):
        self.names = list(names)
        self.values = list(values) if values is not None else [1] * len(names)

    def select(self, names):
        indices = [self.names.index(name) for name in names]
        return FakeImage(names, [self.values[i] for i in indices])

    def rename(self, names):
        return FakeImage(names, self.values)

    def addBands(self, other):
        return FakeImage(self.names + other.names, self.values + other.values)


@pytest.mark.parametrize("contract,radar", [(LEGACY, False), (RADAR, True)])
def test_stack_contract_preserves_legacy_order_and_appends_radar(monkeypatch, contract, radar):
    calls = []
    monkeypatch.setattr(gee_common, "get_composite", lambda *args, **kwargs: FakeImage(OPTICAL))
    monkeypatch.setattr(gee_common, "add_indices", lambda image, suffix: image.addBands(FakeImage([f"{idx}_{suffix}" for idx in INDICES])))
    def get_s1(aoi, start, end, season):
        calls.append((start, end, season))
        return FakeImage(["VV", "VH"], [-12.5, -19.25])
    monkeypatch.setattr(gee_common, "get_s1_composite", get_s1)

    image, names = gee_common.build_multitemporal_stack("aoi", 2024, feature_suffix="23", feature_contract=contract)
    assert names == expected_names("23", radar)
    assert image.names == names
    assert image.values[50:] == ([-12.5, -19.25] * 5 if radar else [])
    assert calls == ([(start, end, season) for season, (start, end) in gee_common.season_date_ranges(2024).items()] if radar else [])


def test_default_profile_and_unknown_contract_fail_before_gee(monkeypatch):
    monkeypatch.setattr(gee_common, "get_composite", lambda *args, **kwargs: FakeImage(OPTICAL))
    monkeypatch.setattr(gee_common, "add_indices", lambda image, suffix: image.addBands(FakeImage([f"{idx}_{suffix}" for idx in INDICES])))
    monkeypatch.setattr(gee_common, "get_s1_composite", lambda *args: pytest.fail("default must not access Sentinel-1"))
    _, names = gee_common.build_multitemporal_stack("aoi", 2023)
    assert names == expected_names("23")
    monkeypatch.setattr(gee_common, "get_composite", lambda *args, **kwargs: pytest.fail("unknown contract must fail before GEE"))
    with pytest.raises(ValueError, match="Contrato"):
        gee_common.build_multitemporal_stack("aoi", 2023, feature_contract="unknown")


def test_s1_collection_filters_and_db_values(monkeypatch):
    calls = []
    class Collection:
        def filterBounds(self, aoi): calls.append(("bounds", aoi)); return self
        def filterDate(self, start, end): calls.append(("dates", start, end)); return self
        def filter(self, item): calls.append(item); return self
        def select(self, bands): calls.append(("select", bands)); return self
        def size(self): return SimpleNamespace(getInfo=lambda: 2)
        def median(self): calls.append(("median",)); return SimpleNamespace(clip=lambda aoi: ("db", aoi, -13.0))
    fake_ee = SimpleNamespace(
        ImageCollection=lambda name: (calls.append(("collection", name)) or Collection()),
        Filter=SimpleNamespace(eq=lambda key, value: ("eq", key, value), listContains=lambda key, value: ("contains", key, value)),
    )
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    assert gee_common.get_s1_composite("aoi", "2023-06-01", "2023-07-31", "inv") == ("db", "aoi", -13.0)
    assert calls == [
        ("collection", "COPERNICUS/S1_GRD"), ("bounds", "aoi"), ("dates", "2023-06-01", "2023-07-31"),
        ("eq", "instrumentMode", "IW"), ("contains", "transmitterReceiverPolarisation", "VV"),
        ("contains", "transmitterReceiverPolarisation", "VH"), ("eq", "orbitProperties_pass", "ASCENDING"),
        ("select", ["VV", "VH"]), ("median",),
    ]


def test_s1_empty_window_has_specific_error(monkeypatch):
    collection = MagicMock()
    for method in ("filterBounds", "filterDate", "filter", "select"):
        getattr(collection, method).return_value = collection
    collection.size.return_value.getInfo.return_value = 0
    fake_ee = SimpleNamespace(ImageCollection=lambda _: collection, Filter=SimpleNamespace(eq=lambda *args: args, listContains=lambda *args: args))
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    with pytest.raises(gee_common.NoSentinel1ScenesError, match="flor.*2023-10-01.*2023-11-15"):
        gee_common.get_s1_composite("aoi", "2023-10-01", "2023-11-15", "flor")
    collection.median.assert_not_called()


def setup_studio(monkeypatch, contract, count=None, suffix="23"):
    image = MagicMock()
    image.unmask.return_value.toFloat.return_value = "export-image"
    features = expected_names(suffix, contract == RADAR)
    if count is not None:
        features = features[:count]
    build = MagicMock(return_value=(image, features))
    monkeypatch.setattr(gee_studio, "build_multitemporal_stack", build)
    monkeypatch.setattr(gee_studio, "initialize", lambda _: None)
    source = MagicMock()
    source.geometry.return_value = "aoi"
    monkeypatch.setattr(gee_studio, "_feature_collection_source", lambda *args: source)
    task = MagicMock(id="task-1")
    ee = MagicMock()
    ee.batch.Export.image.toDrive.return_value = task
    monkeypatch.setitem(sys.modules, "ee", ee)
    return image, features, build, source, ee, task


@pytest.mark.parametrize("contract", [LEGACY, RADAR])
def test_drive_export_uses_requested_contract(monkeypatch, contract):
    _, features, build, _, ee, task = setup_studio(monkeypatch, contract)
    connection = gee_studio.GeeConnection("project-id", None, None, "user_oauth", "token")
    assert gee_studio.export_prediction_stack_to_drive(connection, asset_id=None, source_geojson=None,
        reference_year=2023, file_name_prefix="stack", on_task_created=lambda _: None,
        buffer_m=0, feature_contract=contract) == "task-1"
    assert build.call_args.kwargs["feature_contract"] == contract
    assert build.call_args.kwargs["feature_suffix"] == "23"
    assert build.call_args.kwargs["max_cloud_pct"] == 30
    assert len(features) == (60 if contract == RADAR else 50)
    assert ee.batch.Export.image.toDrive.call_args.kwargs["image"] == "export-image"
    assert ee.batch.Export.image.toDrive.call_args.kwargs["scale"] == 10
    task.start.assert_called_once()


def test_drive_export_defaults_to_legacy_profile(monkeypatch):
    _, _, build, _, ee, _ = setup_studio(monkeypatch, LEGACY)
    connection = gee_studio.GeeConnection("project-id", None, None, "user_oauth", "token")
    gee_studio.export_prediction_stack_to_drive(connection, asset_id=None, source_geojson=None,
        reference_year=2023, file_name_prefix="stack", on_task_created=lambda _: None, buffer_m=0)
    assert build.call_args.kwargs == {"feature_suffix": "23", "max_cloud_pct": 30, "feature_contract": LEGACY}
    assert ee.batch.Export.image.toDrive.call_args.kwargs["scale"] == 10


@pytest.mark.parametrize("contract", [LEGACY, RADAR])
def test_dataset_selectors_and_metadata_match_contract(monkeypatch, tmp_path, contract):
    image, features, build, source, ee, _ = setup_studio(monkeypatch, contract)
    count = MagicMock()
    count.getInfo.return_value = 1
    source.size.return_value = count
    source.filter.return_value.size.return_value = count
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    ee.FeatureCollection.return_value.map.return_value.flatten.return_value = "points"
    image.sampleRegions.return_value.getDownloadURL.return_value = "https://example.test/csv"
    response = MagicMock()
    response.headers = {}
    response.iter_bytes.return_value = [b"clase\n1\n"]
    response.__enter__.return_value = response
    monkeypatch.setattr(gee_studio.httpx, "stream", lambda *args, **kwargs: response)
    connection = gee_studio.GeeConnection("project-id", None, None, "environment")
    result = gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
        feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
        output_path=tmp_path / "data.csv", feature_contract=contract)
    assert build.call_args.kwargs["feature_contract"] == contract
    source.bounds.assert_called_once_with(100)
    assert build.call_args.args[0] is source.bounds.return_value
    assert source.geometry.call_count == 0
    assert image.sampleRegions.return_value.getDownloadURL.call_args.kwargs["selectors"] == features + ["clase", "especie_original", "polygon_id"]
    assert result["metadata"]["feature_contract"] == contract
    assert result["metadata"]["feature_count"] == len(features)
    assert result["metadata"]["feature_names"] == features


def test_dataset_error_logs_cause_without_exposing_signed_url(monkeypatch, tmp_path, caplog):
    image, _, _, source, ee, _ = setup_studio(monkeypatch, RADAR)
    source.size.return_value.getInfo.return_value = 1
    source.filter.return_value.size.return_value.getInfo.return_value = 1
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    image.sampleRegions.return_value.getDownloadURL.side_effect = RuntimeError("Calculation failed https://example.test/?secret=value")
    connection = gee_studio.GeeConnection("project-id", None, None, "environment")
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
            feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
            output_path=tmp_path / "data.csv", feature_contract=RADAR)
    assert error.value.code == "GEE_DATASET_FAILED"
    assert "Calculation failed" in caplog.text
    assert "secret=value" not in caplog.text


def test_dataset_timeout_explains_interactive_limit(monkeypatch, tmp_path):
    image, _, _, source, ee, _ = setup_studio(monkeypatch, RADAR)
    source.size.return_value.getInfo.return_value = 1
    source.filter.return_value.size.return_value.getInfo.return_value = 1
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    EEException = type("EEException", (Exception,), {})
    image.sampleRegions.return_value.getDownloadURL.side_effect = EEException("Computation timed out.")
    connection = gee_studio.GeeConnection("project-id", None, None, "environment")
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
            feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
            output_path=tmp_path / "data.csv", feature_contract=RADAR)
    assert error.value.code == "GEE_COMPUTATION_TIMEOUT"
    assert "Earth Engine agotó el tiempo" in error.value.message


def test_large_dataset_batches_preserve_original_polygon_ids_and_csv(monkeypatch, tmp_path):
    import csv
    monkeypatch.setattr(gee_studio, "MAX_DOWNLOAD_BYTES", 1)
    monkeypatch.setattr(gee_studio, "MAX_DATASET_BYTES", 1024)
    image, _, build, source, ee, _ = setup_studio(monkeypatch, RADAR)
    source.size.return_value.getInfo.return_value = 1201
    source.filter.return_value.size.return_value.getInfo.return_value = 1201
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1201}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    ee.FeatureCollection.return_value.map.return_value.flatten.return_value = "points"
    image.sampleRegions.return_value.getDownloadURL.return_value = "https://example.test/csv"
    bodies = [b'polygon_id,especie_original\n0,"cerezo, rojo"\n',
              b'polygon_id,especie_original\n500,"cerezo\nblanco"\n',
              b'polygon_id,especie_original\n1000,CEREZO\n']
    responses = []
    for body in bodies:
        response = MagicMock()
        response.headers = {}
        response.iter_bytes.return_value = [body]
        response.__enter__.return_value = response
        responses.append(response)
    monkeypatch.setattr(gee_studio.httpx, "stream", MagicMock(side_effect=responses))
    progress = []
    connection = gee_studio.GeeConnection("project-id", None, None, "environment")
    target = tmp_path / "batches.csv"
    result = gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
        feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
        output_path=target, feature_contract=RADAR, progress_callback=lambda done, total: progress.append((done, total)))
    assert [call.args for call in ee.List.sequence.call_args_list] == [(0, 499), (500, 999), (1000, 1200)]
    assert build.call_count == 3
    assert result["metadata"]["batch_count"] == 3
    assert progress[-1] == (3, 3)
    with target.open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [["polygon_id", "especie_original"], ["0", "cerezo, rojo"],
                                            ["500", "cerezo\nblanco"], ["1000", "CEREZO"]]


def test_dataset_batch_enforces_its_separate_size_limit(monkeypatch):
    import tempfile
    monkeypatch.setattr(gee_studio, "MAX_DOWNLOAD_BYTES", 1)
    monkeypatch.setattr(gee_studio, "MAX_DATASET_BYTES", 4)
    response = MagicMock()
    response.headers = {"content-length": "5"}
    response.__enter__.return_value = response
    monkeypatch.setattr(gee_studio.httpx, "stream", lambda *args, **kwargs: response)
    samples = MagicMock()
    samples.getDownloadURL.return_value = "https://example.test/data.csv"

    with tempfile.TemporaryFile(mode="w+b") as part:
        with pytest.raises(gee_studio.GeeStudioError) as error:
            gee_studio._download_dataset_part(
                samples, ["clase"], "dataset", part,
                downloaded_bytes=0, cancel_check=None,
            )

    assert error.value.code == "GEE_DOWNLOAD_TOO_LARGE"


def test_large_dataset_removes_incomplete_output_on_cancel(monkeypatch, tmp_path):
    image, _, _, source, ee, _ = setup_studio(monkeypatch, RADAR)
    source.size.return_value.getInfo.return_value = 501
    source.filter.return_value.size.return_value.getInfo.return_value = 501
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 501}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    image.sampleRegions.return_value.getDownloadURL.return_value = "https://example.test/csv"
    response = MagicMock()
    response.headers = {}
    response.iter_bytes.return_value = [b"clase\n1\n"]
    response.__enter__.return_value = response
    monkeypatch.setattr(gee_studio.httpx, "stream", lambda *args, **kwargs: response)
    def progress(done, total):
        if done == 1:
            raise gee_studio.GeeOperationCancelled("cancelada")
    target = tmp_path / "cancelled.csv"
    connection = gee_studio.GeeConnection("project-id", None, None, "environment")
    with pytest.raises(gee_studio.GeeOperationCancelled):
        gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
            feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
            output_path=target, feature_contract=RADAR, progress_callback=progress)
    assert not target.exists()


@pytest.mark.parametrize("failure", ["http_503", "interrupted_stream"])
def test_retry_transient_download_restarts_partial_batch_without_duplicates(monkeypatch, failure):
    import tempfile
    request = gee_studio.httpx.Request("GET", "https://example.test/csv")
    response_503 = gee_studio.httpx.Response(503, request=request)
    failed = MagicMock()
    failed.__enter__.return_value = failed
    failed.headers = {}
    if failure == "http_503":
        failed.raise_for_status.side_effect = gee_studio.httpx.HTTPStatusError("503", request=request, response=response_503)
    else:
        def interrupted():
            yield b"partial"
            raise gee_studio.httpx.ReadTimeout("interrupted", request=request)
        failed.iter_bytes.return_value = interrupted()
    succeeded = MagicMock()
    succeeded.__enter__.return_value = succeeded
    succeeded.headers = {}
    succeeded.iter_bytes.return_value = [b"header\nvalue\n"]
    monkeypatch.setattr(gee_studio.httpx, "stream", MagicMock(side_effect=[failed, succeeded]))
    monkeypatch.setattr(gee_studio.time, "sleep", lambda _: None)
    samples = MagicMock()
    samples.getDownloadURL.return_value = "https://example.test/csv"
    with tempfile.TemporaryFile(mode="w+b") as part:
        size = gee_studio._download_dataset_part(samples, ["header"], "data", part,
                                                downloaded_bytes=0, cancel_check=None)
        part.seek(0)
        assert part.read() == b"header\nvalue\n"
        assert size == len(b"header\nvalue\n")
    assert samples.getDownloadURL.call_count == 2


def test_csv_and_drive_receive_same_custom_profile_and_parameters(monkeypatch, tmp_path):
    image, features, build, source, ee, _ = setup_studio(monkeypatch, RADAR, suffix="24")
    source.size.return_value.getInfo.return_value = 1
    source.filter.return_value.size.return_value.getInfo.return_value = 1
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    ee.FeatureCollection.return_value.map.return_value.flatten.return_value = "points"
    image.sampleRegions.return_value.getDownloadURL.return_value = "https://example.test/csv"
    response = MagicMock()
    response.headers = {}
    response.iter_bytes.return_value = [b"clase\n1\n"]
    response.__enter__.return_value = response
    monkeypatch.setattr(gee_studio.httpx, "stream", lambda *args, **kwargs: response)
    connection = gee_studio.GeeConnection("project-id", None, None, "user_oauth", "token")
    gee_studio.export_prediction_stack_to_drive(connection, asset_id=None, source_geojson=None,
        reference_year=2023, file_name_prefix="stack", on_task_created=lambda _: None,
        buffer_m=0, feature_contract=RADAR, feature_suffix="24", cloud_filter=17.5, scale=20)
    drive_build = build.call_args
    result = gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
        feature_suffix="24", cloud_filter=17.5, scale=20, points_per_feature=1,
        output_path=tmp_path / "data.csv", feature_contract=RADAR)
    # Dataset sampling uses an envelope while image export retains its AOI;
    # the sensor profile, year and all numerical parameters must still match.
    assert drive_build.args[1:] == build.call_args.args[1:]
    assert drive_build.kwargs == build.call_args.kwargs
    assert drive_build.kwargs == {"feature_suffix": "24", "max_cloud_pct": 17.5, "feature_contract": RADAR}
    assert ee.batch.Export.image.toDrive.call_args.kwargs["scale"] == 20
    assert image.sampleRegions.call_args.kwargs["scale"] == 20
    assert image.sampleRegions.return_value.getDownloadURL.call_args.kwargs["selectors"] == features + ["clase", "especie_original", "polygon_id"]
    assert result["metadata"]["feature_names"] == features


@pytest.mark.parametrize("operation", ["drive", "dataset"])
def test_studio_surfaces_empty_s1_window(monkeypatch, tmp_path, operation):
    _, _, build, source, ee, task = setup_studio(monkeypatch, RADAR)
    build.side_effect = gee_common.NoSentinel1ScenesError("Sentinel-1 flor 2023-10-01 2023-11-15")
    source.size.return_value.getInfo.return_value = 1
    source.filter.return_value.size.return_value.getInfo.return_value = 1
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    connection = gee_studio.GeeConnection("project-id", None, None, "user_oauth", "token")
    with pytest.raises(gee_studio.GeeStudioError) as error:
        if operation == "drive":
            gee_studio.export_prediction_stack_to_drive(connection, asset_id=None, source_geojson=None,
                reference_year=2023, file_name_prefix="stack", on_task_created=lambda _: None,
                buffer_m=0, feature_contract=RADAR)
        else:
            gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
                feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
                output_path=tmp_path / "data.csv", feature_contract=RADAR)
    assert error.value.code == "GEE_NO_SENTINEL1_SCENES"
    assert "flor" in error.value.message
    task.start.assert_not_called()


@pytest.mark.parametrize("operation", ["drive", "dataset"])
def test_unknown_contract_is_rejected_before_initialization(monkeypatch, tmp_path, operation):
    monkeypatch.setattr(gee_studio, "initialize", lambda _: pytest.fail("unexpected GEE initialization"))
    connection = gee_studio.GeeConnection("project-id", None, None, "user_oauth", "token")
    with pytest.raises(gee_studio.GeeStudioError) as error:
        if operation == "drive":
            gee_studio.export_prediction_stack_to_drive(connection, asset_id=None, source_geojson=None,
                reference_year=2023, file_name_prefix="stack", on_task_created=lambda _: None,
                feature_contract="unknown")
        else:
            gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
                feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
                output_path=tmp_path / "data.csv", feature_contract="unknown")
    assert error.value.code == "GEE_FEATURE_CONTRACT_INVALID"


@pytest.mark.parametrize("operation", ["drive", "dataset"])
def test_wrong_band_count_is_rejected_before_export(monkeypatch, tmp_path, operation):
    _, _, _, source, ee, task = setup_studio(monkeypatch, RADAR, count=50)
    source.size.return_value.getInfo.return_value = 1
    source.filter.return_value.size.return_value.getInfo.return_value = 1
    source.aggregate_histogram.return_value.getInfo.return_value = {"CEREZO": 1}
    ee.Feature.return_value.propertyNames.return_value.contains.return_value.getInfo.return_value = True
    connection = gee_studio.GeeConnection("project-id", None, None, "user_oauth", "token")
    with pytest.raises(gee_studio.GeeStudioError, match="60") as error:
        if operation == "drive":
            gee_studio.export_prediction_stack_to_drive(connection, asset_id=None, source_geojson=None,
                reference_year=2023, file_name_prefix="stack", on_task_created=lambda _: None,
                buffer_m=0, feature_contract=RADAR)
        else:
            gee_studio.download_training_dataset(connection, asset_id=None, reference_year=2023,
                feature_suffix="23", cloud_filter=30, scale=10, points_per_feature=1,
                output_path=tmp_path / "data.csv", feature_contract=RADAR)
    assert error.value.code == "GEE_STACK_INVALID"
    task.start.assert_not_called()
