"""
Tests para el módulo de preprocesamiento.
"""

import numpy as np
import pytest

from src.data.preprocessing import (
    calculate_ndvi,
    calculate_ndre,
    calculate_savi,
    calculate_evi,
    calculate_gndvi,
    calculate_all_indices,
    normalize_band,
    create_patches,
    stack_bands,
)


class TestSpectralIndices:
    """Tests para cálculo de índices espectrales."""

    def test_ndvi_basic(self):
        """NDVI debe estar entre -1 y 1."""
        nir = np.array([[0.8, 0.6], [0.4, 0.2]], dtype=np.float32)
        red = np.array([[0.1, 0.3], [0.3, 0.5]], dtype=np.float32)

        ndvi = calculate_ndvi(nir, red)

        assert ndvi.shape == nir.shape
        assert np.all(ndvi >= -1)
        assert np.all(ndvi <= 1)

    def test_ndvi_vegetation(self):
        """Vegetación densa debe tener NDVI alto."""
        nir = np.array([[0.8]])
        red = np.array([[0.1]])

        ndvi = calculate_ndvi(nir, red)
        assert ndvi[0, 0] > 0.6

    def test_ndvi_zero_division(self):
        """NDVI debe manejar división por cero."""
        nir = np.array([[0.0]])
        red = np.array([[0.0]])

        ndvi = calculate_ndvi(nir, red)
        assert ndvi[0, 0] == 0

    def test_ndre_basic(self):
        """NDRE debe estar entre -1 y 1."""
        nir = np.array([[0.8, 0.5], [0.3, 0.7]])
        red_edge = np.array([[0.3, 0.4], [0.2, 0.5]])

        ndre = calculate_ndre(nir, red_edge)

        assert ndre.shape == nir.shape
        assert np.all(ndre >= -1)
        assert np.all(ndre <= 1)

    def test_savi_basic(self):
        """SAVI debe calcularse correctamente."""
        nir = np.array([[0.8]])
        red = np.array([[0.1]])

        savi = calculate_savi(nir, red, l_factor=0.5)
        # SAVI = ((0.8 - 0.1) / (0.8 + 0.1 + 0.5)) * 1.5 = 0.75
        expected = ((0.8 - 0.1) / (0.8 + 0.1 + 0.5)) * 1.5
        assert abs(savi[0, 0] - expected) < 1e-5

    def test_evi_basic(self):
        """EVI debe estar en rango razonable."""
        nir = np.array([[0.8]])
        red = np.array([[0.1]])
        blue = np.array([[0.05]])

        evi = calculate_evi(nir, red, blue)
        assert -1 <= evi[0, 0] <= 1

    def test_gndvi_basic(self):
        """GNDVI debe estar entre -1 y 1."""
        nir = np.array([[0.8]])
        green = np.array([[0.15]])

        gndvi = calculate_gndvi(nir, green)
        assert -1 <= gndvi[0, 0] <= 1

    def test_calculate_all_indices(self):
        """calculate_all_indices debe retornar todos los índices disponibles."""
        bands = {
            "B02": np.random.rand(10, 10).astype(np.float32),
            "B03": np.random.rand(10, 10).astype(np.float32),
            "B04": np.random.rand(10, 10).astype(np.float32),
            "B05": np.random.rand(10, 10).astype(np.float32),
            "B08": np.random.rand(10, 10).astype(np.float32),
        }

        indices = calculate_all_indices(bands)

        assert "NDVI" in indices
        assert "NDRE" in indices
        assert "SAVI" in indices
        assert "EVI" in indices
        assert "GNDVI" in indices


class TestNormalization:
    """Tests para normalización de bandas."""

    def test_minmax_normalization(self):
        """MinMax debe mapear a [0, 1]."""
        band = np.array([[0, 50, 100]], dtype=np.float32)
        normalized = normalize_band(band, method="minmax")

        assert normalized.min() == pytest.approx(0.0)
        assert normalized.max() == pytest.approx(1.0)

    def test_sentinel2_normalization(self):
        """Sentinel-2 divide por 10000."""
        band = np.array([[5000]], dtype=np.float32)
        normalized = normalize_band(band, method="sentinel2")
        assert normalized[0, 0] == pytest.approx(0.5)

    def test_constant_band(self):
        """Banda constante no debe causar error."""
        band = np.array([[5, 5, 5]], dtype=np.float32)
        normalized = normalize_band(band, method="minmax")
        assert np.all(normalized == 0)


class TestPatches:
    """Tests para generación de patches."""

    def test_create_patches_2d(self):
        """Patches 2D deben tener el tamaño correcto."""
        image = np.random.rand(512, 512)
        patches, positions, _ = create_patches(image, patch_size=256, overlap=0)

        assert len(patches) == 4
        assert all(p.shape == (256, 256) for p in patches)

    def test_create_patches_3d(self):
        """Patches 3D deben preservar canales."""
        image = np.random.rand(6, 512, 512)
        patches, positions, _ = create_patches(image, patch_size=256, overlap=0)

        assert len(patches) == 4
        assert all(p.shape == (6, 256, 256) for p in patches)

    def test_create_patches_with_mask(self):
        """Patches deben incluir máscara si se provee."""
        image = np.random.rand(256, 256)
        mask = np.random.randint(0, 2, (256, 256))
        patches, positions, mask_patches = create_patches(
            image, patch_size=128, overlap=0, mask=mask
        )

        assert len(patches) == len(mask_patches)

    def test_stack_bands(self):
        """Stack debe tener forma correcta (C, H, W)."""
        bands = {
            "B02": np.random.rand(100, 100),
            "B03": np.random.rand(100, 100),
            "B04": np.random.rand(100, 100),
        }
        stacked = stack_bands(bands, order=["B02", "B03", "B04"])
        assert stacked.shape == (3, 100, 100)
