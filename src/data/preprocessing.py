"""
Módulo de preprocesamiento de imágenes satelitales.

Incluye:
- Cálculo de índices espectrales (NDVI, NDRE, SAVI, EVI, GNDVI)
- Composición de bandas
- Normalización
- Generación de patches para entrenamiento
"""

import numpy as np
from pathlib import Path
from typing import Optional

from loguru import logger


def calculate_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """
    Calcula el Normalized Difference Vegetation Index (NDVI).

    NDVI = (NIR - Red) / (NIR + Red)

    Rango: [-1, 1]
    - Valores altos (>0.6): Vegetación densa y saludable
    - Valores medios (0.2-0.6): Vegetación moderada
    - Valores bajos (<0.2): Suelo desnudo, agua, urbano

    Args:
        nir: Banda NIR (B08 en Sentinel-2)
        red: Banda Red (B04 en Sentinel-2)

    Returns:
        Array con valores NDVI
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    denominator = nir + red
    ndvi = np.where(denominator == 0, 0, (nir - red) / denominator)
    return np.clip(ndvi, -1, 1)


def calculate_ndre(nir: np.ndarray, red_edge: np.ndarray) -> np.ndarray:
    """
    Calcula el Normalized Difference Red Edge Index (NDRE).

    NDRE = (NIR - RedEdge) / (NIR + RedEdge)

    Más sensible al contenido de clorofila que NDVI.
    Útil para diferenciar tipos de cultivos.

    Args:
        nir: Banda NIR (B08 en Sentinel-2)
        red_edge: Banda Red Edge (B05 en Sentinel-2)

    Returns:
        Array con valores NDRE
    """
    nir = nir.astype(np.float32)
    red_edge = red_edge.astype(np.float32)
    denominator = nir + red_edge
    ndre = np.where(denominator == 0, 0, (nir - red_edge) / denominator)
    return np.clip(ndre, -1, 1)


def calculate_savi(
    nir: np.ndarray, red: np.ndarray, l_factor: float = 0.5
) -> np.ndarray:
    """
    Calcula el Soil Adjusted Vegetation Index (SAVI).

    SAVI = ((NIR - Red) / (NIR + Red + L)) × (1 + L)

    Minimiza la influencia del brillo del suelo.
    L=0.5 funciona bien para la mayoría de condiciones.

    Args:
        nir: Banda NIR (B08)
        red: Banda Red (B04)
        l_factor: Factor de ajuste de suelo (default 0.5)

    Returns:
        Array con valores SAVI
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    denominator = nir + red + l_factor
    savi = np.where(
        denominator == 0, 0, ((nir - red) / denominator) * (1 + l_factor)
    )
    return savi


def calculate_evi(
    nir: np.ndarray, red: np.ndarray, blue: np.ndarray
) -> np.ndarray:
    """
    Calcula el Enhanced Vegetation Index (EVI).

    EVI = 2.5 × (NIR - Red) / (NIR + 6×Red - 7.5×Blue + 1)

    Mejora la sensibilidad en áreas de alta biomasa y reduce
    la influencia atmosférica.

    Args:
        nir: Banda NIR (B08)
        red: Banda Red (B04)
        blue: Banda Blue (B02)

    Returns:
        Array con valores EVI
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    blue = blue.astype(np.float32)
    denominator = nir + 6.0 * red - 7.5 * blue + 1.0
    evi = np.where(denominator == 0, 0, 2.5 * (nir - red) / denominator)
    return np.clip(evi, -1, 1)


def calculate_gndvi(nir: np.ndarray, green: np.ndarray) -> np.ndarray:
    """
    Calcula el Green Normalized Difference Vegetation Index (GNDVI).

    GNDVI = (NIR - Green) / (NIR + Green)

    Más sensible a la concentración de clorofila que NDVI.

    Args:
        nir: Banda NIR (B08)
        green: Banda Green (B03)

    Returns:
        Array con valores GNDVI
    """
    nir = nir.astype(np.float32)
    green = green.astype(np.float32)
    denominator = nir + green
    gndvi = np.where(denominator == 0, 0, (nir - green) / denominator)
    return np.clip(gndvi, -1, 1)


def calculate_all_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Calcula todos los índices espectrales a partir de las bandas.

    Args:
        bands: Diccionario con bandas {'B02': array, 'B03': array, ...}

    Returns:
        Diccionario con índices calculados
    """
    indices = {}

    if "B08" in bands and "B04" in bands:
        indices["NDVI"] = calculate_ndvi(bands["B08"], bands["B04"])
        indices["SAVI"] = calculate_savi(bands["B08"], bands["B04"])

    if "B08" in bands and "B05" in bands:
        indices["NDRE"] = calculate_ndre(bands["B08"], bands["B05"])

    if "B08" in bands and "B04" in bands and "B02" in bands:
        indices["EVI"] = calculate_evi(bands["B08"], bands["B04"], bands["B02"])

    if "B08" in bands and "B03" in bands:
        indices["GNDVI"] = calculate_gndvi(bands["B08"], bands["B03"])

    return indices


def load_band(filepath: str | Path) -> np.ndarray:
    """
    Carga una banda desde un archivo GeoTIFF.

    Args:
        filepath: Ruta al archivo .tif

    Returns:
        Array numpy con los datos de la banda
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio no instalado. Ejecutar: pip install rasterio")

    with rasterio.open(filepath) as src:
        band = src.read(1)
        return band


def load_multiband_image(
    directory: str | Path, band_names: list[str] = None
) -> dict[str, np.ndarray]:
    """
    Carga múltiples bandas desde un directorio.

    Args:
        directory: Directorio con archivos de bandas (B02.tif, B03.tif, etc.)
        band_names: Lista de bandas a cargar (default: todas las disponibles)

    Returns:
        Diccionario {nombre_banda: array}
    """
    directory = Path(directory)
    if band_names is None:
        band_names = ["B02", "B03", "B04", "B05", "B08", "B11"]

    bands = {}
    for band_name in band_names:
        band_file = directory / f"{band_name}.tif"
        if band_file.exists():
            bands[band_name] = load_band(band_file)
            logger.debug(f"Cargada banda {band_name}: shape={bands[band_name].shape}")
        else:
            logger.warning(f"Banda {band_name} no encontrada en {directory}")

    return bands


def normalize_band(band: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normaliza una banda espectral.

    Args:
        band: Array de la banda
        method: Método de normalización ('minmax', 'zscore', 'sentinel2')

    Returns:
        Banda normalizada
    """
    band = band.astype(np.float32)

    if method == "minmax":
        min_val = np.nanmin(band)
        max_val = np.nanmax(band)
        if max_val - min_val == 0:
            return np.zeros_like(band)
        return (band - min_val) / (max_val - min_val)

    elif method == "zscore":
        mean = np.nanmean(band)
        std = np.nanstd(band)
        if std == 0:
            return np.zeros_like(band)
        return (band - mean) / std

    elif method == "sentinel2":
        # Sentinel-2 L2A reflectancia: dividir por 10000
        return band / 10000.0

    else:
        raise ValueError(f"Método de normalización desconocido: {method}")


def create_patches(
    image: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    mask: Optional[np.ndarray] = None,
) -> tuple[list[np.ndarray], list[tuple[int, int]], Optional[list[np.ndarray]]]:
    """
    Divide una imagen en patches con overlap opcional.

    Args:
        image: Imagen de entrada (H, W) o (C, H, W)
        patch_size: Tamaño del patch en píxeles
        overlap: Píxeles de solapamiento entre patches
        mask: Máscara de etiquetas opcional (mismas dimensiones que image)

    Returns:
        Tupla de (patches, posiciones, mask_patches)
    """
    if image.ndim == 2:
        h, w = image.shape
    else:
        _, h, w = image.shape

    stride = patch_size - overlap
    patches = []
    positions = []
    mask_patches = [] if mask is not None else None

    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            if image.ndim == 2:
                patch = image[y : y + patch_size, x : x + patch_size]
            else:
                patch = image[:, y : y + patch_size, x : x + patch_size]

            patches.append(patch)
            positions.append((y, x))

            if mask is not None:
                mask_patch = mask[y : y + patch_size, x : x + patch_size]
                mask_patches.append(mask_patch)

    logger.info(
        f"Generados {len(patches)} patches de {patch_size}x{patch_size} "
        f"con stride={stride}"
    )

    return patches, positions, mask_patches


def stack_bands(bands: dict[str, np.ndarray], order: list[str] = None) -> np.ndarray:
    """
    Apila bandas en un array multicanal (C, H, W).

    Args:
        bands: Diccionario {nombre_banda: array}
        order: Orden de las bandas en el stack

    Returns:
        Array (num_bands, H, W)
    """
    if order is None:
        order = ["B02", "B03", "B04", "B05", "B08", "B11"]

    available = [b for b in order if b in bands]
    if not available:
        raise ValueError("No hay bandas disponibles para apilar")

    stacked = np.stack([bands[b] for b in available], axis=0)
    logger.info(f"Stack de bandas: {available}, shape={stacked.shape}")
    return stacked


def preprocess_image(
    image_dir: str | Path,
    output_dir: str | Path,
    patch_size: int = 256,
    normalize_method: str = "sentinel2",
) -> dict:
    """
    Pipeline completo de preprocesamiento para una imagen.

    1. Carga bandas
    2. Normaliza
    3. Calcula índices
    4. Genera stack
    5. Crea patches

    Args:
        image_dir: Directorio con las bandas de la imagen
        output_dir: Directorio de salida
        patch_size: Tamaño de patch
        normalize_method: Método de normalización

    Returns:
        Diccionario con información del procesamiento
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cargar bandas
    bands = load_multiband_image(image_dir)

    if not bands:
        raise ValueError(f"No se encontraron bandas en {image_dir}")

    # 2. Normalizar
    normalized_bands = {
        name: normalize_band(band, method=normalize_method)
        for name, band in bands.items()
    }

    # 3. Calcular índices
    indices = calculate_all_indices(normalized_bands)

    # 4. Stack
    stacked = stack_bands(normalized_bands)

    # 5. Patches
    patches, positions, _ = create_patches(stacked, patch_size=patch_size)

    # Guardar resultados
    results = {
        "image_dir": str(image_dir),
        "num_bands": len(bands),
        "shape": stacked.shape,
        "num_patches": len(patches),
        "indices": list(indices.keys()),
    }

    # Guardar patches como numpy arrays
    patches_dir = output_dir / "patches"
    patches_dir.mkdir(exist_ok=True)

    for i, patch in enumerate(patches):
        np.save(patches_dir / f"patch_{i:04d}.npy", patch)

    # Guardar índices
    indices_dir = output_dir / "indices"
    indices_dir.mkdir(exist_ok=True)

    for name, index_array in indices.items():
        np.save(indices_dir / f"{name}.npy", index_array)

    logger.info(f"Preprocesamiento completado: {results}")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocesar imágenes satelitales")
    parser.add_argument("--input", type=str, required=True, help="Directorio de entrada")
    parser.add_argument("--output", type=str, required=True, help="Directorio de salida")
    parser.add_argument("--patch-size", type=int, default=256)

    args = parser.parse_args()
    preprocess_image(args.input, args.output, args.patch_size)
