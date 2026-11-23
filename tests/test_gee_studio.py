from pathlib import Path

import pytest

from src.data import gee_studio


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
