"""
Lógica común para construir composites multitemporales Sentinel-2
vía Google Earth Engine (GEE).

Adaptado de modelo_Vargas/01_build_dataset_aumentodataset.py, generalizado
para:
- Ser reutilizable tanto por el script de construcción del dataset de
  entrenamiento (scripts/build_training_dataset.py) como por el enriquecedor
  de inferencia en vivo (src/data/gee_enricher.py).
- Calcular las ventanas de fecha estacionales dinámicamente respecto a un
  año de referencia, en vez de tener fechas fijas a 2020-2021 como el
  script original.

5 estaciones del ciclo agrícola del cerezo en Chile central:
  inv (invierno), pre (prefloración), flor (floración), ver (verano), oto (otoño)
"""

from __future__ import annotations

import threading

from src.spectral.eurocrops_proxy import (
    EUROCROPS_HEMP_CONTRACTS,
    EUROCROPS_HEMP_S2_7B,
    EUROCROPS_HEMP_S2_MATROS_8B,
    MATROS_ANGLE_FEATURE,
    MATROS_S2A_REFERENCE,
    S2_BANDS as EUROCROPS_S2_BANDS,
)

BANDS = ["B2", "B3", "B4", "B5", "B8", "B11", "B12"]
INDICES = ["NDVI", "NDRE", "EVI"]
S1_BANDS = ["VV", "VH"]
SENTINEL2_FEATURE_CONTRACT = "cerezo_sentinel2_50_v1"
SENTINEL2_SENTINEL1_FEATURE_CONTRACT = "cerezo_sentinel2_sentinel1_60_v1"
FEATURE_CONTRACT_BAND_COUNTS = {
    SENTINEL2_FEATURE_CONTRACT: 50,
    SENTINEL2_SENTINEL1_FEATURE_CONTRACT: 60,
    EUROCROPS_HEMP_S2_7B: 7,
    EUROCROPS_HEMP_S2_MATROS_8B: 8,
}

GEE_OPERATION_LOCK = threading.RLock()  # ee.Initialize() comparte estado por proceso


class NoSentinelScenesError(RuntimeError):
    """No hay escenas que satisfagan la ventana temporal y el filtro de nubes."""


class NoSentinel1ScenesError(NoSentinelScenesError):
    """No hay escenas Sentinel-1 para una ventana estacional."""


def feature_contract_band_count(feature_contract: str) -> int:
    """Resuelve contratos conocidos antes de iniciar operaciones remotas."""
    try:
        return FEATURE_CONTRACT_BAND_COUNTS[feature_contract]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Contrato de features no soportado: {feature_contract!r}") from exc


def ensure_initialized(project_id: str | None = None) -> None:
    """
    Reinicializa Earth Engine para la identidad de entorno. Studio también usa
    ee.Initialize en el mismo proceso para usuarios OAuth; cachear aquí una
    inicialización permitiría usar por accidente las credenciales de otro.
    """
    import os
    import ee

    project_id = project_id or os.environ.get("GEE_PROJECT_ID")
    key_path = os.environ.get("GEE_SERVICE_ACCOUNT_KEY_PATH")
    email = os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL")

    if key_path and email:
        credentials = ee.ServiceAccountCredentials(email, key_path)
        ee.Initialize(credentials, project=project_id)
    else:
        # Fallback: credenciales de usuario ya autenticadas localmente
        # (`earthengine authenticate`), útil en desarrollo.
        ee.Initialize(project=project_id)


# (mes_inicio, día_inicio, mes_fin, día_fin) relativos al año de la estación.
# año_offset: 0 = mismo año que el "año de floración" de referencia,
#             1 = año siguiente (verano y otoño caen en el año calendario siguiente).
SEASON_WINDOWS: dict[str, dict] = {
    "inv":  {"start": (6, 1),   "end": (7, 31),   "year_offset_start": 0, "year_offset_end": 0},
    "pre":  {"start": (8, 1),   "end": (9, 15),   "year_offset_start": 0, "year_offset_end": 0},
    "flor": {"start": (10, 1),  "end": (11, 15),  "year_offset_start": 0, "year_offset_end": 0},
    "ver":  {"start": (12, 1),  "end": (1, 31),   "year_offset_start": 0, "year_offset_end": 1},
    "oto":  {"start": (3, 1),   "end": (4, 30),   "year_offset_start": 1, "year_offset_end": 1},
}


def season_date_ranges(reference_year: int) -> dict[str, tuple[str, str]]:
    """
    Calcula las ventanas de fecha (YYYY-MM-DD, YYYY-MM-DD) para las 5 estaciones,
    relativas a `reference_year` (el año en que cae la temporada de invierno/floración).

    Args:
        reference_year: año en que caen las temporadas inv/pre/flor (ver/oto caen
            parcial o totalmente en `reference_year + 1`).

    Returns:
        {"inv": ("2023-06-01", "2023-07-31"), "pre": (...), ...}
    """
    ranges = {}
    for season, w in SEASON_WINDOWS.items():
        y_start = reference_year + w["year_offset_start"]
        y_end = reference_year + w["year_offset_end"]
        m_start, d_start = w["start"]
        m_end, d_end = w["end"]
        ranges[season] = (
            f"{y_start:04d}-{m_start:02d}-{d_start:02d}",
            f"{y_end:04d}-{m_end:02d}-{d_end:02d}",
        )
    return ranges


def column_suffix(reference_year: int, suffix: str | None = None) -> str:
    """Sufijo de columna por estación, p.ej. 'inv23' para reference_year=2023."""
    return suffix if suffix is not None else f"{reference_year % 100:02d}"


def mask_s2(image):
    """Enmascara nubes usando SCL y normaliza reflectancia a [0,1]."""
    # QA60 estuvo enmascarada para escenas Sentinel-2 entre ene-2022 y feb-2024.
    # SCL evita dejar completamente vacíos ciclos agrícolas como el de 2022.
    scl = image.select("SCL")
    mask = (
        scl.mask()
        .And(scl.neq(0))
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return (
        image.updateMask(mask)
        .divide(10000)
        .copyProperties(image, ["system:time_start"])
    )


def get_composite(aoi, start_date: str, end_date: str, max_cloud_pct: float = 30):
    """Composite mediano de Sentinel-2 L2A sobre `aoi` entre `start_date` y `end_date`."""
    import ee

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
        .map(mask_s2)
    )
    if not collection.size().getInfo():
        raise NoSentinelScenesError(
            f"No hay escenas Sentinel-2 para {start_date} a {end_date} con el filtro actual de nubes."
        )
    return collection.median().clip(aoi)


def get_s1_composite(aoi, start_date: str, end_date: str, season: str):
    """Mediana VV/VH en dB de Sentinel-1 GRD IW ascendente para una ventana."""
    import ee

    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        .select(S1_BANDS)
    )
    if not collection.size().getInfo():
        raise NoSentinel1ScenesError(
            f"No hay escenas Sentinel-1 para la ventana {season} ({start_date} a {end_date}) "
            "con modo IW, VV/VH y órbita ascendente."
        )
    return collection.median().clip(aoi)


def add_indices(image, suffix: str):
    """Añade bandas NDVI_<suffix>, NDRE_<suffix>, EVI_<suffix> a `image`."""
    ndvi = image.normalizedDifference(["B8", "B4"]).rename(f"NDVI_{suffix}")
    ndre = image.normalizedDifference(["B8", "B5"]).rename(f"NDRE_{suffix}")
    evi = image.expression(
        "2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))",
        {
            "NIR": image.select("B8"),
            "RED": image.select("B4"),
            "BLUE": image.select("B2"),
        },
    ).rename(f"EVI_{suffix}")
    return image.addBands([ndvi, ndre, evi])


def build_multitemporal_stack(
    aoi,
    date_reference_year: int,
    feature_suffix: str | None = None,
    max_cloud_pct: float = 30,
    feature_contract: str = SENTINEL2_FEATURE_CONTRACT,
):
    """
    Construye las 50 bandas ópticas; el contrato opcional añade 10 bandas VV/VH.

    Los dos sensores usan las mismas ventanas, cuyo extremo final es exclusivo
    en filterDate; esto preserva el comportamiento histórico. Compartir ventanas
    no implica observaciones simultáneas. La escala por sí sola no fija CRS ni
    alineación de cuadrícula entre muestreo CSV y exportación raster.

    Importante: `date_reference_year` y `feature_suffix` son conceptos separados.
    - `date_reference_year` determina qué imágenes Sentinel-2 reales se consultan
      (debe ser el ciclo agrícola más reciente disponible para inferencia en vivo).
    - `feature_suffix` determina el SUFIJO de los nombres de columna (p.ej. "23"),
      que debe coincidir EXACTAMENTE con el sufijo usado al entrenar el modelo
      (`CherryRandomForest.feature_names`), independientemente de qué año real
      se esté consultando. Si no se especifica, se deriva de `date_reference_year`.

    Esto permite que el modelo entrenado con datos de 2023 ("B8_inv23") siga
    siendo válido para inferencia sobre imágenes de años posteriores: el nombre
    de columna se mantiene fijo, solo cambia la imagen real detrás de él.

    Returns:
        (ee.Image stack, list[str] feature_names en el mismo orden que las bandas del stack)
    """
    feature_contract_band_count(feature_contract)

    if feature_contract in EUROCROPS_HEMP_CONTRACTS:
        # EuroCrops was sampled from one June–September growing-season
        # composite. Keeping that single-window recipe is what makes its CSV
        # predictors reproducible at GEE stack export / raster inference.
        start = f"{int(date_reference_year)}-06-01"
        end = f"{int(date_reference_year)}-10-01"
        composite = get_composite(aoi, start, end, max_cloud_pct=max_cloud_pct).select(EUROCROPS_S2_BANDS)
        stack = composite.rename(list(EUROCROPS_S2_BANDS))
        feature_names = list(EUROCROPS_S2_BANDS)
        if feature_contract == EUROCROPS_HEMP_S2_MATROS_8B:
            reference_norm = float(sum(float(value) ** 2 for value in MATROS_S2A_REFERENCE) ** 0.5)
            dot = None
            squared_norm = None
            for band, reference_value in zip(EUROCROPS_S2_BANDS, MATROS_S2A_REFERENCE, strict=True):
                value = composite.select(band)
                product = value.multiply(float(reference_value))
                square = value.pow(2)
                dot = product if dot is None else dot.add(product)
                squared_norm = square if squared_norm is None else squared_norm.add(square)
            sample_norm = squared_norm.sqrt()
            cosine = dot.divide(sample_norm.multiply(reference_norm)).max(-1).min(1)
            angle = cosine.acos().multiply(180.0 / 3.141592653589793)
            angle = angle.rename(MATROS_ANGLE_FEATURE).updateMask(sample_norm.gt(0))
            stack = stack.addBands(angle)
            feature_names.append(MATROS_ANGLE_FEATURE)
        return stack, feature_names

    suf = column_suffix(date_reference_year, feature_suffix)
    date_ranges = season_date_ranges(date_reference_year)

    composites = {}
    for season, (start, end) in date_ranges.items():
        composite = get_composite(aoi, start, end, max_cloud_pct=max_cloud_pct)
        composites[season] = add_indices(composite, f"{season}{suf}")

    stack = None
    feature_names: list[str] = []
    for season in SEASON_WINDOWS:
        band_names = [f"{b}_{season}{suf}" for b in BANDS]
        renamed = composites[season].select(BANDS).rename(band_names)
        stack = renamed if stack is None else stack.addBands(renamed)
        feature_names.extend(band_names)

    for season in SEASON_WINDOWS:
        index_names = [f"{idx}_{season}{suf}" for idx in INDICES]
        stack = stack.addBands(composites[season].select(index_names))
        feature_names.extend(index_names)

    if feature_contract == SENTINEL2_SENTINEL1_FEATURE_CONTRACT:
        for season, (start, end) in date_ranges.items():
            names = [f"{band}_{season}{suf}" for band in S1_BANDS]
            radar = get_s1_composite(aoi, start, end, season).rename(names)
            stack = stack.addBands(radar)
            feature_names.extend(names)

    return stack, feature_names
