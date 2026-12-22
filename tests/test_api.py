"""
Tests para la API REST.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


class TestAPIRoot:
    """Tests para endpoints básicos."""

    def test_root(self):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert data["version"] == "0.1.0"

    def test_health(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestParcelasEndpoints:
    """Tests para endpoints de parcelas."""

    def test_listar_parcelas(self):
        response = client.get("/parcelas/")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert all("id" in parcela for parcela in data)

    def test_listar_parcelas_filtro_region(self):
        response = client.get("/parcelas/?region=O'Higgins")
        assert response.status_code == 200
        data = response.json()
        assert all(p["region"] == "O'Higgins" for p in data)

    def test_listar_parcelas_filtro_confidence(self):
        response = client.get("/parcelas/?confidence_min=0.85")
        assert response.status_code == 200
        data = response.json()
        assert all(p["confidence"] >= 0.85 for p in data)

    def test_obtener_parcela(self):
        response = client.get("/parcelas/1")
        if response.status_code == 404:
            pytest.skip("No parcel 1 in the fresh integration database")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == 1

    def test_obtener_parcela_no_existe(self):
        response = client.get("/parcelas/9999")
        assert response.status_code == 404

    def test_historial_parcela(self):
        response = client.get("/parcelas/1/historial")
        if response.status_code == 404:
            pytest.skip("No parcel 1 in the fresh integration database")
        assert response.status_code == 200
        data = response.json()
        assert "fechas" in data
        assert "indices" in data
        assert "NDVI" in data["indices"]


class TestAnalisisEndpoints:
    """Tests para endpoints de análisis."""

    def test_comparar_parcelas(self):
        response = client.post(
            "/analisis/comparar",
            json={"parcela_ids": [1, 2, 3], "indices": ["NDVI", "NDRE"]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["parcelas_comparadas"] == 3

    def test_ejecutar_inferencia(self):
        response = client.post(
            "/analisis/inferencia",
            json={
                "bbox": [-71.5, -34.8, -70.0, -33.8],
                "model_type": "baseline_rf",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "parcelas_detectadas" in data
        assert data["model_type"] == "baseline_rf"

    def test_obtener_indices(self):
        response = client.get("/analisis/indices/1")
        assert response.status_code == 200
        data = response.json()
        assert "indices" in data
        assert "NDVI" in data["indices"]


class TestEstadisticasEndpoints:
    """Tests para endpoints de estadísticas."""

    def test_estadisticas_region(self):
        response = client.get("/estadisticas/region")
        assert response.status_code == 200
        data = response.json()
        assert "regiones" in data
        assert "totales" in data

    def test_tendencias(self):
        response = client.get("/estadisticas/tendencias")
        assert response.status_code == 200
        data = response.json()
        assert "años" in data
        assert "superficie_cerezo_ha" in data

    def test_resumen(self):
        response = client.get("/estadisticas/resumen")
        assert response.status_code == 200
        data = response.json()
        assert "modelo_activo" in data
        assert "f1_score" in data
