"""
Módulo de descarga de imágenes satelitales Sentinel-2.

Utiliza la API de Copernicus Open Access Hub para descargar
imágenes multiespectrales de áreas de interés.
"""

import os
from pathlib import Path
from datetime import date
from typing import Optional

import yaml
from loguru import logger


def load_config(config_path: str = "config/settings.yaml") -> dict:
    """Carga configuración desde archivo YAML."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_sentinel2(
    bbox: list[float],
    date_start: str,
    date_end: str,
    output_dir: str = "data/raw/",
    max_cloud_cover: int = 20,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> list[Path]:
    """
    Descarga imágenes Sentinel-2 Level-2A para un área y rango de fechas.

    Args:
        bbox: Bounding box [lon_min, lat_min, lon_max, lat_max]
        date_start: Fecha inicio (YYYY-MM-DD)
        date_end: Fecha fin (YYYY-MM-DD)
        output_dir: Directorio de salida
        max_cloud_cover: Cobertura máxima de nubes (%)
        username: Usuario de Copernicus (o variable de entorno COPERNICUS_USER)
        password: Contraseña de Copernicus (o variable de entorno COPERNICUS_PASS)

    Returns:
        Lista de rutas a los archivos descargados
    """
    try:
        from sentinelsat import SentinelAPI
    except ImportError:
        logger.error("sentinelsat no instalado. Ejecutar: pip install sentinelsat")
        raise

    # Credenciales
    user = username or os.environ.get("COPERNICUS_USER", "")
    pwd = password or os.environ.get("COPERNICUS_PASS", "")

    if not user or not pwd:
        raise ValueError(
            "Credenciales de Copernicus no configuradas. "
            "Establecer COPERNICUS_USER y COPERNICUS_PASS como variables de entorno "
            "o pasarlas como argumentos."
        )

    # Conectar a la API
    api = SentinelAPI(user, pwd, "https://apihub.copernicus.eu/apihub")

    # Crear footprint desde bbox
    from shapely.geometry import box

    footprint = box(bbox[0], bbox[1], bbox[2], bbox[3]).wkt

    # Buscar productos
    logger.info(
        f"Buscando imágenes Sentinel-2 en [{bbox}] "
        f"desde {date_start} hasta {date_end}"
    )

    products = api.query(
        footprint,
        date=(date_start, date_end),
        platformname="Sentinel-2",
        producttype="S2MSI2A",
        cloudcoverpercentage=(0, max_cloud_cover),
    )

    logger.info(f"Encontradas {len(products)} imágenes")

    if len(products) == 0:
        logger.warning("No se encontraron imágenes con los criterios especificados")
        return []

    # Crear directorio de salida
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Descargar
    downloaded_files = []
    for product_id, product_info in products.items():
        logger.info(f"Descargando: {product_info['title']}")
        try:
            result = api.download(product_id, directory_path=str(output_path))
            downloaded_files.append(Path(result["path"]))
        except Exception as e:
            logger.error(f"Error descargando {product_info['title']}: {e}")

    logger.info(f"Descargadas {len(downloaded_files)} imágenes exitosamente")
    return downloaded_files


def download_from_planetary_computer(
    bbox: list[float],
    date_start: str,
    date_end: str,
    output_dir: str = "data/raw/",
    max_cloud_cover: int = 20,
) -> list[Path]:
    """
    Descarga imágenes Sentinel-2 desde Microsoft Planetary Computer (gratuito).

    Alternativa a Copernicus Hub que no requiere registro previo.

    Args:
        bbox: Bounding box [lon_min, lat_min, lon_max, lat_max]
        date_start: Fecha inicio (YYYY-MM-DD)
        date_end: Fecha fin (YYYY-MM-DD)
        output_dir: Directorio de salida
        max_cloud_cover: Cobertura máxima de nubes (%)

    Returns:
        Lista de rutas a los archivos descargados
    """
    try:
        import pystac_client
        import planetary_computer
    except ImportError:
        logger.error(
            "pystac-client y planetary-computer no instalados. "
            "Ejecutar: pip install pystac-client planetary-computer"
        )
        raise

    # Conectar al catálogo
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    # Buscar items
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{date_start}/{date_end}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )

    items = list(search.items())
    logger.info(f"Encontrados {len(items)} items en Planetary Computer")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    downloaded_files = []
    bands_to_download = ["B02", "B03", "B04", "B05", "B08", "B11"]

    for item in items:
        item_dir = output_path / item.id
        item_dir.mkdir(exist_ok=True)

        for band in bands_to_download:
            if band in item.assets:
                asset = item.assets[band]
                band_path = item_dir / f"{band}.tif"

                if not band_path.exists():
                    logger.info(f"Descargando {item.id}/{band}")
                    import httpx

                    href = planetary_computer.sign(asset.href)
                    response = httpx.get(href)
                    band_path.write_bytes(response.content)

                downloaded_files.append(band_path)

    return downloaded_files


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Descargar imágenes Sentinel-2")
    parser.add_argument("--region", type=str, help="Región de búsqueda")
    parser.add_argument("--dates", type=str, help="Rango de fechas (start,end)")
    parser.add_argument("--config", type=str, default="config/settings.yaml")
    parser.add_argument("--source", choices=["copernicus", "planetary"], default="planetary")

    args = parser.parse_args()

    config = load_config(args.config)

    bbox = config["sentinel"]["aoi"]["bbox"]
    if args.dates:
        date_start, date_end = args.dates.split(",")
    else:
        date_start = config["sentinel"]["search"]["date_range"]["start"]
        date_end = config["sentinel"]["search"]["date_range"]["end"]

    if args.source == "planetary":
        files = download_from_planetary_computer(bbox, date_start, date_end)
    else:
        files = download_sentinel2(bbox, date_start, date_end)

    print(f"Archivos descargados: {len(files)}")
