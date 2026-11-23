"""Regression tests for the GeoCrop Studio raster contract."""

from __future__ import annotations

import numpy as np

from src.api.routes.studio import _default_preview_band_indexes, _raster_band_names, _render_raster_preview, _resolve_raster_band_indexes


class _RasterPreviewFixture:
    def __init__(self, descriptions: tuple[str | None, ...], colorinterp: tuple[str, ...] | None = None):
        self.descriptions = descriptions
        self.colorinterp = colorinterp or ()
        self.count = len(descriptions)

    def tags(self, _index: int) -> dict[str, str]:
        return {}


def test_rgb_preview_resolves_zero_padded_sentinel_band_names() -> None:
    raster = _RasterPreviewFixture(("B02_flor23", "B03_flor23", "B04_flor23", "B08_flor23"))

    assert _default_preview_band_indexes(raster) == [3, 2, 1]


def test_rgb_preview_uses_color_interpretation_when_available() -> None:
    raster = _RasterPreviewFixture((None, None, None), ("blue", "green", "red"))

    assert _default_preview_band_indexes(raster) == [3, 2, 1]


def test_rgb_preview_falls_back_to_natural_order_for_unnamed_spectral_stack() -> None:
    raster = _RasterPreviewFixture((None,) * 50)

    assert _default_preview_band_indexes(raster) == [3, 2, 1]


def test_rgb_preview_keeps_channel_order_and_returns_rgb_pixels() -> None:
    class RasterWithPixels(_RasterPreviewFixture):
        width = 2
        height = 2

        def read(self, indexes, out_shape, masked):
            assert out_shape == (3, 2, 2)
            assert masked is True
            bands = {
                1: [[0, 10], [20, 30]],
                2: [[30, 20], [10, 0]],
                3: [[5, 5], [5, 5]],
            }
            return np.ma.stack([np.ma.array(bands[index]) for index in indexes])

    rendered = _render_raster_preview(RasterWithPixels((None, None, None)), [1, 2, 3])

    assert rendered.shape == (2, 2, 3)
    assert rendered.dtype == np.uint8
    assert rendered[0, 0].tolist() == [0, 255, 0]
    assert rendered[1, 1].tolist() == [255, 0, 0]


def test_raster_bands_accept_a_unique_acquisition_year_suffix() -> None:
    indexes, missing, aliases = _resolve_raster_band_indexes(
        ["B11_flor", "NDVI_inv"],
        ("B11_flor23", "NDVI_inv23"),
    )

    assert indexes == [1, 2]
    assert missing == []
    assert aliases == {"B11_flor": "B11_flor23", "NDVI_inv": "NDVI_inv23"}


def test_raster_bands_prefer_exact_names_over_aliases() -> None:
    indexes, missing, aliases = _resolve_raster_band_indexes(
        ["B11_flor"],
        ("B11_flor23", "B11_flor"),
    )

    assert indexes == [2]
    assert missing == []
    assert aliases == {}


def test_ambiguous_suffixes_are_rejected() -> None:
    indexes, missing, aliases = _resolve_raster_band_indexes(
        ["B11_flor"],
        ("B11_flor23", "B11_flor24"),
    )

    assert indexes == []
    assert missing == ["B11_flor"]
    assert aliases == {}


def test_case_insensitive_duplicate_band_descriptions_are_rejected() -> None:
    indexes, missing, aliases = _resolve_raster_band_indexes(
        ["B11_flor"],
        ("B11_flor", "b11_FLOR"),
    )

    assert indexes == []
    assert missing == ["B11_flor"]
    assert aliases == {}


def test_two_features_cannot_resolve_to_the_same_raster_band() -> None:
    indexes, missing, aliases = _resolve_raster_band_indexes(
        ["B11_flor", "B11_flor23"],
        ("B11_flor23",),
    )

    assert indexes == []
    assert missing == ["B11_flor", "B11_flor23"]
    assert aliases == {}


def test_prediction_resolves_band_names_from_tiff_tags() -> None:
    class TaggedRaster(_RasterPreviewFixture):
        def tags(self, index: int) -> dict[str, str]:
            return {"band_name": ("B11_flor23", "NDVI_inv23")[index - 1]}

    raster = TaggedRaster((None, None))
    names = tuple(_raster_band_names(raster))
    indexes, missing, _ = _resolve_raster_band_indexes(["B11_flor", "NDVI_inv"], names)
    assert indexes == [1, 2]
    assert missing == []
