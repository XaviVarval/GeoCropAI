import numpy as np
import pytest

from src.spectral.srf import integrate_band


def test_constant_reflectance_survives_nonuniform_grids():
    result = integrate_band(
        np.array([400, 451, 537, 700]), np.array([0.3] * 4),
        np.array([420, 470, 530, 620]), np.array([0, 1, 1, 0]),
    )
    assert result.reflectance == pytest.approx(0.3)
    assert result.response_coverage == pytest.approx(1)


def test_truncated_response_is_rejected():
    with pytest.raises(ValueError, match="coverage"):
        integrate_band(
            np.array([450, 500, 550]), np.array([0.2, 0.2, 0.2]),
            np.array([400, 500, 600]), np.array([1, 1, 1]),
        )


def test_invalid_axis_is_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        integrate_band(
            np.array([500, 400]), np.array([0.2, 0.3]),
            np.array([400, 500]), np.array([1, 1]),
        )
