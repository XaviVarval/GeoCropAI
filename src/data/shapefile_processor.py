"""
Procesador de archivos shapefile para análisis con Random Forest.

Soporta dos modos de operación:

MODO CATASTRO (recomendado cuando hay columna de especie/cultivo):
  - Detecta automáticamente la columna de especie (ESPECIE, CULTIVO, etc.)
  - Usa 'CEREZO' como etiqueta positiva (ground truth)
  - Construye features desde: área, método de riego, geometría
  - Entrena el RF con datos reales y calcula métricas de accuracy

MODO ESPECTRAL (cuando hay índices satelitales):
  - Busca columnas NDVI, NDRE, bandas Sentinel-2, etc.
  - Estrategia resiliente de 4 niveles con imputación inteligente
"""

import io
import os
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

# ---------------------------------------------------------------------------
# Constantes: modo espectral (índices satelitales)
# ---------------------------------------------------------------------------
COLUMN_ALIASES: dict[str, list[str]] = {
    "NDVI": [
        "ndvi", "NDVI", "ndvi_mean", "NDVI_mean", "mean_ndvi", "ndvi_avg",
        "ndvi_med", "VI_NDVI", "vi_ndvi", "Ndvi",
    ],
    "NDRE": [
        "ndre", "NDRE", "ndre_mean", "NDRE_mean", "mean_ndre", "ndre_avg",
        "ndre_med", "VI_NDRE", "vi_ndre", "Ndre",
    ],
    "SAVI": ["savi", "SAVI", "savi_mean", "SAVI_mean", "savi_avg", "VI_SAVI"],
    "EVI":  ["evi",  "EVI",  "evi_mean",  "EVI_mean",  "evi_avg",  "VI_EVI"],
    "GNDVI": ["gndvi", "GNDVI", "gndvi_mean", "GNDVI_mean", "gndvi_avg"],
    "B02_mean": ["B02", "b02", "blue", "BLUE", "B02_mean", "band_blue", "band2",
                 "banda2", "banda_azul", "b2", "B2", "band02", "S2_B02", "SR_B2"],
    "B03_mean": ["B03", "b03", "green", "GREEN", "B03_mean", "band_green", "band3",
                 "banda3", "banda_verde", "b3", "B3", "band03", "S2_B03", "SR_B3"],
    "B04_mean": ["B04", "b04", "red", "RED", "B04_mean", "band_red", "band4",
                 "banda4", "banda_roja", "b4", "B4", "band04", "S2_B04", "SR_B4"],
    "B05_mean": ["B05", "b05", "rededge", "RE", "red_edge", "RedEdge",
                 "B05_mean", "band5", "banda5", "b5", "B5", "S2_B05"],
    "B08_mean": ["B08", "b08", "nir", "NIR", "B08_mean", "band_nir", "band8",
                 "banda8", "b8", "B8", "band08", "infrarrojo", "S2_B08", "SR_B5"],
    "B11_mean": ["B11", "b11", "swir", "SWIR", "B11_mean", "band_swir", "band11",
                 "banda11", "b11", "S2_B11", "SR_B6"],
    "NDVI_std": ["ndvi_std", "NDVI_std", "std_ndvi", "ndvi_desv", "NDVI_SD"],
    "NDRE_std": ["ndre_std", "NDRE_std", "std_ndre", "ndre_desv", "NDRE_SD"],
}

REQUIRED_FEATURES: list[str] = list(COLUMN_ALIASES.keys())
VALID_EXTENSIONS: set[str] = {".shp", ".dbf", ".prj", ".shx", ".cpg", ".qmd", ".zip"}
MAX_SHAPEFILE_ZIP_MEMBERS = 256
MAX_SHAPEFILE_ZIP_UNCOMPRESSED_BYTES = int(
    os.environ.get("GEOCROPAI_MAX_SHAPEFILE_UNCOMPRESSED_BYTES", str(512 * 1024 * 1024))
)


def _extract_shapefile_archive(archive, destination: Path) -> None:
    """Extract a bounded shapefile ZIP without trusting its central directory."""
    root = destination.resolve()
    seen: set[str] = set()
    allowed_data_suffixes = {".shp", ".dbf", ".shx", ".prj", ".cpg", ".qmd"}
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_SHAPEFILE_ZIP_MEMBERS:
            raise ValueError(f"El ZIP supera el límite de {MAX_SHAPEFILE_ZIP_MEMBERS} archivos")
        declared_size = sum(info.file_size for info in infos)
        if declared_size > MAX_SHAPEFILE_ZIP_UNCOMPRESSED_BYTES:
            limit_mb = MAX_SHAPEFILE_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)
            raise ValueError(f"El ZIP supera el límite de {limit_mb} MB descomprimidos")

        written_total = 0
        for info in infos:
            raw_name = info.filename
            normalized_name = raw_name.replace("\\", "/")
            relative = PurePosixPath(normalized_name)
            if (
                not raw_name
                or "\x00" in raw_name
                or relative.is_absolute()
                or not relative.parts
                or PureWindowsPath(raw_name).drive
                or any(part in {"", ".", ".."} for part in relative.parts)
            ):
                raise ValueError(f"El ZIP contiene una ruta inválida: {raw_name!r}")

            mode = (info.external_attr >> 16) & 0o170000
            is_directory = info.is_dir()
            if mode == stat.S_IFLNK or (mode not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError(f"El ZIP contiene un archivo especial no permitido: {raw_name!r}")
            if info.flag_bits & 0x1:
                raise ValueError(f"El ZIP contiene un archivo cifrado: {raw_name!r}")
            normalized_key = "/".join(relative.parts).casefold().rstrip("/")
            if normalized_key in seen:
                raise ValueError(f"El ZIP contiene nombres duplicados: {raw_name!r}")
            seen.add(normalized_key)

            target = root.joinpath(*relative.parts)
            resolved_target = target.resolve()
            if resolved_target != root and root not in resolved_target.parents:
                raise ValueError(f"El ZIP contiene una ruta inválida: {raw_name!r}")
            if is_directory:
                target.mkdir(parents=True, exist_ok=True)
                continue

            # Unrelated files are ignored, but still count toward the declared
            # archive-wide limit so they cannot be used as a storage bomb.
            if target.suffix.lower() not in allowed_data_suffixes:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            file_written = 0
            with zf.open(info, "r") as source, target.open("xb") as output:
                while chunk := source.read(1024 * 1024):
                    file_written += len(chunk)
                    written_total += len(chunk)
                    if written_total > MAX_SHAPEFILE_ZIP_UNCOMPRESSED_BYTES:
                        raise ValueError("El ZIP supera el límite de extracción configurado")
                    output.write(chunk)
            if file_written != info.file_size:
                raise ValueError(f"El tamaño extraído no coincide para {raw_name!r}")

# ---------------------------------------------------------------------------
# Constantes: modo catastro (etiqueta de especie)
# ---------------------------------------------------------------------------
LABEL_COLUMN_ALIASES: list[str] = [
    "ESPECIE", "especie", "Especie",
    "ESPECI", "especi",          # truncado a 10 chars
    "CULTIVO", "cultivo", "Cultivo",
    "TIPO_CULT", "tipo_cult", "TIPO_C",
    "SPECIES", "species", "Species",
    "CROP", "crop", "CROP_TYPE",
    "VARIEDAD", "variedad",
    "CLASE", "clase", "CLASS",
]

CHERRY_KEYWORDS: list[str] = [
    "CEREZO", "CHERRY", "CEREZA", "PRUNUS AVIUM", "CERISE",
]

AREA_COLUMN_ALIASES: list[str] = [
    "SUP_FRUTAL", "sup_frutal", "AREA_HA", "area_ha", "AREA", "area",
    "HECTAREAS", "hectareas", "SUPERFICIE", "superficie",
    "SUP", "sup", "HA", "ha", "SHAPE_AREA", "shape_area",
]

RIEGO_COLUMN_ALIASES: list[str] = [
    "MET_RIEGO", "met_riego", "RIEGO", "riego", "MET_IRRIG",
    "IRRIGACION", "irrigacion", "IRRIGATION", "irrigation",
]


# ---------------------------------------------------------------------------
# Helpers para derivación de índices espectrales
# ---------------------------------------------------------------------------
def _safe_ratio(a, b):
    if a is None or b is None:
        return None
    denom = a + b
    return np.where(denom == 0, 0.0, (a - b) / denom).clip(-1, 1)


def _safe_savi(nir, red):
    if nir is None or red is None:
        return None
    L = 0.5
    denom = nir + red + L
    return np.where(denom == 0, 0.0, ((nir - red) / denom) * (1 + L))


def _safe_evi(nir, red, blue):
    if nir is None or red is None or blue is None:
        return None
    denom = nir + 6.0 * red - 7.5 * blue + 1.0
    return np.where(denom == 0, 0.0, 2.5 * (nir - red) / denom).clip(-1, 1)


_DERIVABLE = {
    "NDVI":  lambda b: _safe_ratio(b.get("B08_mean"), b.get("B04_mean")),
    "NDRE":  lambda b: _safe_ratio(b.get("B08_mean"), b.get("B05_mean")),
    "GNDVI": lambda b: _safe_ratio(b.get("B08_mean"), b.get("B03_mean")),
    "SAVI":  lambda b: _safe_savi(b.get("B08_mean"), b.get("B04_mean")),
    "EVI":   lambda b: _safe_evi(b.get("B08_mean"), b.get("B04_mean"), b.get("B02_mean")),
}


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------
class ShapefileProcessor:
    """Procesa shapefiles y extrae features para el modelo Random Forest."""

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------

    def load_from_path(self, shp_path: Path) -> gpd.GeoDataFrame:
        gdf = gpd.read_file(shp_path)
        logger.info(f"Shapefile cargado: {len(gdf)} geometrías, CRS: {gdf.crs}")
        return gdf

    def load_from_zip_bytes(self, zip_bytes: bytes) -> gpd.GeoDataFrame:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir).resolve()
            _extract_shapefile_archive(io.BytesIO(zip_bytes), tmp_path)
            shp_files = [
                path for path in tmp_path.rglob("*")
                if path.is_file() and path.suffix.lower() == ".shp"
            ]
            if not shp_files:
                raise ValueError("El ZIP no contiene ningún archivo .shp")
            if len(shp_files) > 1:
                raise ValueError("El ZIP contiene más de un shapefile; deja solo el que quieras cargar")
            gdf = gpd.read_file(shp_files[0])
        logger.info(f"ZIP procesado: {len(gdf)} geometrías, CRS: {gdf.crs}")
        return gdf

    def load_from_zip_path(self, zip_path: Path) -> gpd.GeoDataFrame:
        """Load a ZIP from disk without duplicating its compressed bytes in RAM."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir).resolve()
            _extract_shapefile_archive(zip_path, tmp_path)
            shp_files = [
                path for path in tmp_path.rglob("*")
                if path.is_file() and path.suffix.lower() == ".shp"
            ]
            if not shp_files:
                raise ValueError("El ZIP no contiene ningún archivo .shp")
            if len(shp_files) > 1:
                raise ValueError("El ZIP contiene más de un shapefile; deja solo el que quieras cargar")
            gdf = gpd.read_file(shp_files[0])
        logger.info(f"ZIP procesado: {len(gdf)} geometrías, CRS: {gdf.crs}")
        return gdf

    def load_from_upload_dir(self, upload_dir: Path) -> gpd.GeoDataFrame:
        shp_files = list(upload_dir.rglob("*.shp"))
        if not shp_files:
            raise ValueError(
                "No se encontró ningún archivo .shp. "
                "Suba el archivo .shp junto con .dbf y .shx."
            )
        gdf = gpd.read_file(shp_files[0])
        logger.info(f"Cargado desde directorio: {len(gdf)} geometrías, CRS: {gdf.crs}")
        return gdf

    # ------------------------------------------------------------------
    # Detección de modo: catastro vs espectral
    # ------------------------------------------------------------------

    def _find_column(self, gdf: gpd.GeoDataFrame, aliases: list[str]) -> str | None:
        """Busca la primera columna que coincida con algún alias (case-insensitive)."""
        col_lower = {c.lower(): c for c in gdf.columns if c != "geometry"}
        for alias in aliases:
            if alias in gdf.columns:
                return alias
            if alias.lower() in col_lower:
                return col_lower[alias.lower()]
        return None

    def detect_label_column(self, gdf: gpd.GeoDataFrame) -> str | None:
        """Retorna el nombre de la columna de especie/cultivo si existe."""
        return self._find_column(gdf, LABEL_COLUMN_ALIASES)

    def is_cherry(self, value: str | None) -> bool:
        """Determina si un valor de especie corresponde a cerezo."""
        if value is None:
            return False
        v = str(value).upper().strip()
        return any(kw in v for kw in CHERRY_KEYWORDS)

    # ------------------------------------------------------------------
    # MODO CATASTRO: features desde columnas de catastro frutal
    # ------------------------------------------------------------------

    def build_catastro_features(
        self, gdf: gpd.GeoDataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, dict]:
        """
        Construye matriz de features y etiquetas desde un catastro frutal.

        Features generadas:
          - area_ha:       Área en hectáreas (SUP_FRUTAL u otras)
          - poly_area_ha:  Área de la geometría proyectada en ha
          - perimetro_km:  Perímetro en km
          - compacidad:    4π·área / perímetro² (índice de forma)
          - centroid_lon/lat: coordenadas del centroide en WGS84
          - riego_*:       One-hot encoding del método de riego (hasta 5)

        Returns:
            (features_df, labels_array, meta_dict)
        """
        label_col = self.detect_label_column(gdf)
        area_col  = self._find_column(gdf, AREA_COLUMN_ALIASES)
        riego_col = self._find_column(gdf, RIEGO_COLUMN_ALIASES)

        logger.info(
            f"Columnas catastro detectadas → "
            f"label={label_col!r}, área={area_col!r}, riego={riego_col!r}"
        )

        features: dict[str, pd.Series] = {}

        # 1. Área en ha desde columna existente
        if area_col:
            features["area_ha"] = pd.to_numeric(gdf[area_col], errors="coerce").fillna(0.0)

        # 2. Features geométricas (proyectar a UTM)
        geo = self._compute_geometric_features(gdf)
        features.update(geo)

        # 3. Columnas numéricas adicionales (excepto geometría y área ya incluida)
        skip = {label_col, area_col, riego_col, "geometry"}
        for col in gdf.columns:
            if col in skip or col == "geometry":
                continue
            if pd.api.types.is_numeric_dtype(gdf[col]):
                s = pd.to_numeric(gdf[col], errors="coerce").fillna(0.0)
                features[f"num_{col}"] = s

        # 4. One-hot encoding del método de riego
        riego_dummies: dict[str, pd.Series] = {}
        if riego_col:
            riego_norm = gdf[riego_col].str.upper().str.strip().fillna("OTRO")
            top_riego = riego_norm.value_counts().head(5).index.tolist()
            for cat in top_riego:
                key = f"riego_{cat[:8].lower().replace(' ', '_')}"
                riego_dummies[key] = (riego_norm == cat).astype(float)
            riego_dummies["riego_otro"] = (
                ~riego_norm.isin(top_riego)
            ).astype(float)
            features.update(riego_dummies)

        # 5. Etiquetas
        if label_col:
            labels = gdf[label_col].apply(self.is_cherry).astype(int).values
        else:
            labels = np.zeros(len(gdf), dtype=int)

        features_df = pd.DataFrame(features, index=gdf.index)
        features_df = features_df.fillna(0.0)

        # Estadísticas del catastro
        unique_species = (
            gdf[label_col].value_counts().to_dict() if label_col else {}
        )
        n_cherry = int(labels.sum())
        meta = {
            "label_column":   label_col,
            "area_column":    area_col,
            "riego_column":   riego_col,
            "feature_names":  list(features_df.columns),
            "n_cherry":       n_cherry,
            "n_no_cherry":    len(labels) - n_cherry,
            "especies":       {str(k): int(v) for k, v in unique_species.items()},
            "superficie_cherry_ha": float(
                gdf.loc[labels.astype(bool), area_col].sum()
                if area_col else 0.0
            ),
        }

        logger.info(
            f"Features catastro: {list(features_df.columns)[:8]}... "
            f"| Cerezos: {n_cherry}/{len(labels)}"
        )
        return features_df, labels, meta

    # ------------------------------------------------------------------
    # MODO ESPECTRAL: features desde índices satelitales
    # ------------------------------------------------------------------

    def extract_features(
        self, gdf: gpd.GeoDataFrame
    ) -> tuple[pd.DataFrame, list[str], list[str], list[str], str]:
        """
        Extrae features con estrategia resiliente (modo espectral).
        Returns: (features_df, found_direct, derived, imputed_zero, strategy)
        """
        features_df = pd.DataFrame(index=gdf.index)
        found_direct: list[str] = []
        derived: list[str] = []
        imputed_zero: list[str] = []

        col_lower_map = {c.lower(): c for c in gdf.columns if c != "geometry"}
        actual_cols = set(gdf.columns) - {"geometry"}
        logger.info(f"Columnas en shapefile: {sorted(actual_cols)}")

        # Nivel 1: alias directos
        for feature_name, aliases in COLUMN_ALIASES.items():
            matched_col = None
            for alias in aliases:
                if alias in actual_cols:
                    matched_col = alias
                    break
                if alias.lower() in col_lower_map:
                    matched_col = col_lower_map[alias.lower()]
                    break
            if matched_col:
                features_df[feature_name] = pd.to_numeric(
                    gdf[matched_col], errors="coerce"
                )
                found_direct.append(feature_name)

        # Nivel 2: derivar índices desde bandas
        band_values = {
            k: features_df[k]
            for k in ["B02_mean", "B03_mean", "B04_mean", "B05_mean", "B08_mean", "B11_mean"]
            if k in features_df.columns and not features_df[k].isna().all()
        }
        for idx_name, derive_fn in _DERIVABLE.items():
            if idx_name not in found_direct:
                result = derive_fn(band_values)
                if result is not None:
                    features_df[idx_name] = result
                    derived.append(idx_name)

        # Nivel 3: features geométricas en slots vacíos
        geo_features = self._compute_geometric_features(gdf)
        _GEO_SLOTS = [("NDVI_std", "area_norm"), ("NDRE_std", "compacidad")]
        for model_slot, geo_key in _GEO_SLOTS:
            if model_slot not in found_direct and model_slot not in derived:
                if geo_key in geo_features:
                    features_df[model_slot] = geo_features[geo_key]
                    derived.append(model_slot)

        # Nivel 4: columnas numéricas genéricas
        spectral_slots = ["NDVI", "NDRE", "SAVI", "EVI", "GNDVI",
                          "B02_mean", "B03_mean", "B04_mean", "B05_mean",
                          "B08_mean", "B11_mean"]
        found_spectral = [f for f in spectral_slots if f in found_direct or f in derived]
        if not found_spectral:
            numeric_cols = [
                c for c in gdf.columns
                if c != "geometry"
                and pd.api.types.is_numeric_dtype(gdf[c])
                and gdf[c].notna().any()
            ]
            for slot, num_col in zip(spectral_slots, numeric_cols):
                series = pd.to_numeric(gdf[num_col], errors="coerce")
                vmin, vmax = series.min(), series.max()
                if vmax > vmin:
                    series = 2 * (series - vmin) / (vmax - vmin) - 1
                features_df[slot] = series.fillna(0.0)
                derived.append(slot)
            # Rellenar con geo si quedan slots
            remaining = [f for f in spectral_slots if f not in derived]
            for slot, geo_series in zip(remaining, list(geo_features.values())):
                features_df[slot] = geo_series
                derived.append(slot)

        # Nivel 5: imputar con 0
        for feature_name in REQUIRED_FEATURES:
            if feature_name not in features_df.columns:
                features_df[feature_name] = 0.0
                imputed_zero.append(feature_name)
        for col in features_df.columns:
            if features_df[col].isna().all():
                features_df[col] = 0.0
            else:
                features_df[col] = features_df[col].fillna(features_df[col].median())

        if found_direct:
            strategy = "spectral_direct"
        elif derived and any(d in ["NDVI", "NDRE", "EVI", "GNDVI", "SAVI"] for d in derived):
            strategy = "spectral_derived"
        elif derived:
            strategy = "numeric_or_geometric"
        else:
            strategy = "zeros_only"

        return features_df, found_direct, derived, imputed_zero, strategy

    # ------------------------------------------------------------------
    # Features geométricas
    # ------------------------------------------------------------------

    def _compute_geometric_features(self, gdf: gpd.GeoDataFrame) -> dict:
        """Calcula área, perímetro, compacidad y centroides desde la geometría."""
        try:
            proj_gdf = gdf.copy()
            # Proyectar a UTM si es geográfico
            if proj_gdf.crs and proj_gdf.crs.is_geographic:
                utm = proj_gdf.estimate_utm_crs()
                proj_gdf = proj_gdf.to_crs(utm)

            area_m2    = proj_gdf.geometry.area.replace(0, np.nan)
            perimeter  = proj_gdf.geometry.length.replace(0, np.nan)
            area_ha    = area_m2 / 10_000
            perim_km   = perimeter / 1_000
            compacidad = (4 * np.pi * area_m2) / (perimeter ** 2)

            def _norm(s: pd.Series) -> pd.Series:
                vmin, vmax = s.min(), s.max()
                if vmax > vmin:
                    return ((s - vmin) / (vmax - vmin)) * 2 - 1
                return pd.Series(0.0, index=s.index)

            # Centroides en WGS84
            wgs_gdf = gdf.copy()
            if wgs_gdf.crs and wgs_gdf.crs.to_epsg() != 4326:
                wgs_gdf = wgs_gdf.to_crs(epsg=4326)
            centroids = wgs_gdf.geometry.centroid

            return {
                "area_norm":     _norm(area_ha.fillna(0)),
                "compacidad":    _norm(compacidad.fillna(0)),
                "perimetro_norm": _norm(perim_km.fillna(0)),
                "poly_area_ha":  area_ha.fillna(0),
                "perimetro_km":  perim_km.fillna(0),
                "compacidad_raw": compacidad.fillna(0),
                "centroid_lon":  centroids.x,
                "centroid_lat":  centroids.y,
            }
        except Exception as exc:
            logger.warning(f"No se pudieron calcular features geométricas: {exc}")
            return {}

    # ------------------------------------------------------------------
    # Metadata e información del shapefile
    # ------------------------------------------------------------------

    def get_info(self, gdf: gpd.GeoDataFrame) -> dict:
        numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
        geom_counts  = gdf.geom_type.value_counts().to_dict()
        bbox         = gdf.total_bounds.round(6).tolist()
        return {
            "n_geometrias":      len(gdf),
            "crs":               str(gdf.crs) if gdf.crs else "Sin CRS",
            "columnas":          [c for c in gdf.columns if c != "geometry"],
            "columnas_numericas": [c for c in numeric_cols],
            "bbox":              bbox,
            "tipo_geometria":    {str(k): int(v) for k, v in geom_counts.items()},
        }

    # ------------------------------------------------------------------
    # Serialización de resultados
    # ------------------------------------------------------------------

    def to_result_features(
        self,
        gdf: gpd.GeoDataFrame,
        predictions: list[dict],
        label_col: str | None = None,
    ) -> list[dict]:
        """
        Combina GeoDataFrame + predicciones para la respuesta JSON.
        Incluye la etiqueta real si está disponible.
        """
        out_gdf = gdf.copy()
        if out_gdf.crs and out_gdf.crs.to_epsg() != 4326:
            try:
                out_gdf = out_gdf.to_crs(epsg=4326)
            except Exception:
                pass

        result = []
        for idx, (_, row) in enumerate(out_gdf.iterrows()):
            pred = predictions[idx] if idx < len(predictions) else {}
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            centroid = geom.centroid

            attrs = {}
            for k, v in row.items():
                if k == "geometry":
                    continue
                if hasattr(v, "item"):
                    v = v.item()
                if isinstance(v, float) and (v != v):
                    v = None
                attrs[k] = v

            entry = {
                "id":         idx,
                "latitude":   round(centroid.y, 6),
                "longitude":  round(centroid.x, 6),
                "is_cherry":  pred.get("is_cherry", False),
                "confidence": round(pred.get("confidence", 0.0), 4),
                "attributes": attrs,
            }
            # Añadir ground truth si hay columna de etiqueta
            if label_col and label_col in row.index:
                entry["especie_real"] = str(row[label_col])
                entry["ground_truth_cherry"] = self.is_cherry(row[label_col])

            result.append(entry)
        return result
