import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.data import gee_studio
from src.api.v1_schemas import GeeDatasetRequest


def _service_account_bytes() -> bytes:
    return (
        b'{"type":"service_account","project_id":"teledeteccion-497716",'
        b'"private_key_id":"test-key","private_key":"-----BEGIN PRIVATE KEY-----\\nTEST\\n-----END PRIVATE KEY-----\\n",'
        b'"client_email":"gee-test@teledeteccion-497716.iam.gserviceaccount.com",'
        b'"client_id":"123"}'
    )


def test_validate_asset_id_accepts_project_asset():
    asset = "projects/teledeteccion-497716/assets/CEREZO_2022_MAULE_CC"
    assert gee_studio.validate_asset_id(asset) == asset


def test_validate_asset_id_rejects_non_asset_url():
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio.validate_asset_id("https://example.com/asset")
    assert error.value.code == "GEE_ASSET_INVALID"


def test_save_service_account_uses_restrictive_permissions(tmp_path: Path):
    path, payload, digest = gee_studio.save_service_account(tmp_path, 7, _service_account_bytes())
    assert path.name == "service_account.json"
    assert payload["client_email"].startswith("gee-test@")
    assert len(digest) == 64
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
    connection = gee_studio.resolve_connection(
        data_root=tmp_path,
        project_id=7,
        metadata={"project_id": payload["project_id"], "service_account_email": payload["client_email"]},
    )
    assert connection.configured is True
    assert connection.source == "project"


def test_parse_service_account_rejects_user_credentials():
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio.parse_service_account(b'{"type":"authorized_user"}')
    assert error.value.code == "GEE_CREDENTIALS_INVALID"


def test_asset_permission_failure_explains_service_account_access():
    class Data:
        @staticmethod
        def getAsset(_asset_id):
            raise RuntimeError("Asset does not exist or doesn't allow this operation")

    class EarthEngine:
        data = Data()

    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio._get_asset_info(EarthEngine, "projects/example/assets/plots")

    assert error.value.code == "GEE_ASSET_UNAVAILABLE"
    assert "cuenta Google o de servicio" in error.value.message


def test_asset_permission_helper_passes_asset_metadata_through():
    expected = {"id": "projects/example/assets/plots", "type": "TABLE"}

    class Data:
        @staticmethod
        def getAsset(_asset_id):
            return expected

    class EarthEngine:
        data = Data()

    assert gee_studio._get_asset_info(EarthEngine, expected["id"]) == expected


def test_research_source_ids_are_stable_for_geojson_geometry_and_order_independent():
    source = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"ESPECIE": "CEREZO"}, "geometry": {"type": "Point", "coordinates": [-72.1, -34.1]}},
            {"type": "Feature", "properties": {"ESPECIE": "MANZANO"}, "geometry": {"type": "Point", "coordinates": [-72.2, -34.2]}},
        ],
    }
    prepared, strategy = gee_studio._prepare_geojson_source_ids(source)
    reordered, _ = gee_studio._prepare_geojson_source_ids(
        {"type": "FeatureCollection", "features": list(reversed(source["features"]))}
    )
    expected = {
        tuple(feature["geometry"]["coordinates"]): feature["properties"]["geocrop_source_polygon_id"]
        for feature in prepared["features"]
    }
    actual = {
        tuple(feature["geometry"]["coordinates"]): feature["properties"]["geocrop_source_polygon_id"]
        for feature in reordered["features"]
    }

    assert strategy == "geometry_sha256"
    assert expected == actual
    assert all(value.startswith("geom_") for value in expected.values())
    assert "geocrop_source_polygon_id" not in source["features"][0]["properties"]


def test_research_source_ids_reject_duplicate_explicit_property_values():
    source = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"id": "same"}, "geometry": {"type": "Point", "coordinates": [0, 0]}},
            {"type": "Feature", "properties": {"id": "same"}, "geometry": {"type": "Point", "coordinates": [1, 1]}},
        ],
    }
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio._prepare_geojson_source_ids(source, "id")
    assert error.value.code == "GEE_SOURCE_ID_DUPLICATE"


@pytest.mark.parametrize(
    "values, expected_code",
    [(["parcel-1", "   "], "GEE_SOURCE_ID_MISSING"),
     ([" parcel-1", "parcel-2"], "GEE_SOURCE_ID_INVALID"),
     (["parcel-1", "parcel-1"], "GEE_SOURCE_ID_DUPLICATE")],
)
def test_asset_source_ids_reject_empty_padded_or_duplicate_values(values, expected_code):
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio._validate_source_id_values(values, strict_padding=True)
    assert error.value.code == expected_code


def test_asset_source_id_collection_must_match_polygon_count():
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio._validate_asset_source_ids(["parcel-1"], 2, "system:index")
    assert error.value.code == "GEE_SOURCE_ID_MISSING"


def test_spatial_research_metadata_is_optional_and_accepts_source_id_property():
    default_request = GeeDatasetRequest(asset_id="projects/example/assets/orchards")
    research_request = GeeDatasetRequest(
        asset_id="projects/example/assets/orchards",
        include_spatial_metadata=True,
        source_id_property="parcel_uid",
    )

    assert default_request.include_spatial_metadata is False
    assert default_request.source_id_property is None
    assert research_request.include_spatial_metadata is True
    assert research_request.source_id_property == "parcel_uid"


def test_spatial_research_metadata_rejects_invalid_source_id_property():
    with pytest.raises(ValidationError):
        GeeDatasetRequest(
            asset_id="projects/example/assets/orchards",
            include_spatial_metadata=True,
            source_id_property="parcel uid",
        )
