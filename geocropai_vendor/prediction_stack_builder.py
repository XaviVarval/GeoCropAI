# ==========================================================
# GeoCropAI
# Prediction Stack Builder Engine
# ==========================================================

import ee

from config import (
    PROJECT_ID,
    S2_CLOUD_FILTER,
    S2_SCALE,
    PREDICTION_STACK_ASSET_ID,
    PREDICTION_STACK_SEASON,
    PREDICTION_STACK_BUFFER_METERS,
    PREDICTION_STACK_EXPORT_FOLDER,
    PREDICTION_STACK_EXPORT_PREFIX,
)


class PredictionStackBuilder:
    """Construye y exporta el stack multitemporal para predicción."""

    def __init__(self):
        self.season = PREDICTION_STACK_SEASON
        self.next_year = self.season + 1
        self.roi = None
        self.composites = {}
        self.stack = None

    def initialize_earth_engine(self):
        # El config.py original asume `earthengine authenticate` interactivo
        # previo (no disponible dentro del contenedor). Se usa la misma
        # cuenta de servicio ya configurada para Proyecto_2 (ver
        # src/data/gee_common.py:ensure_initialized), leída de las variables
        # de entorno que ya monta docker-compose.yml en el servicio `api`.
        import os

        key_path = os.environ.get("GEE_SERVICE_ACCOUNT_KEY_PATH")
        email = os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL")

        if key_path and email:
            credentials = ee.ServiceAccountCredentials(email, key_path)
            ee.Initialize(credentials, project=PROJECT_ID)
        else:
            ee.Initialize(project=PROJECT_ID)

        print("Earth Engine conectado correctamente")

    def build_dates(self):
        return {
            "inv23": (f"{self.season}-06-01", f"{self.season}-07-31"),
            "pre23": (f"{self.season}-08-01", f"{self.season}-09-15"),
            "flor23": (f"{self.season}-10-01", f"{self.season}-11-15"),
            "ver23": (f"{self.season}-12-01", f"{self.next_year}-01-31"),
            "oto23": (f"{self.next_year}-03-01", f"{self.next_year}-04-30"),
        }

    def load_roi(self):
        print("Cargando zona de predicción...")

        sector = ee.FeatureCollection(PREDICTION_STACK_ASSET_ID)

        self.roi = (
            sector
            .geometry()
            .buffer(PREDICTION_STACK_BUFFER_METERS)
        )

        print("Zona cargada correctamente")

    def mask_s2(self, image):
        qa = image.select("QA60")

        cloud = 1 << 10
        cirrus = 1 << 11

        mask = (
            qa.bitwiseAnd(cloud).eq(0)
            .And(qa.bitwiseAnd(cirrus).eq(0))
        )

        return (
            image
            .updateMask(mask)
            .divide(10000)
            .copyProperties(image, ["system:time_start"])
        )

    def get_composite(self, start_date, end_date):
        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(self.roi)
            .filterDate(start_date, end_date)
            .filter(
                ee.Filter.lt(
                    "CLOUDY_PIXEL_PERCENTAGE",
                    S2_CLOUD_FILTER
                )
            )
            .map(self.mask_s2)
        )

        count = collection.size().getInfo()

        print(f"{start_date} -> {end_date} | imágenes: {count}")

        return (
            collection
            .median()
            .clip(self.roi)
        )

    def add_indices(self, image, suffix):
        ndvi = (
            image
            .normalizedDifference(["B8", "B4"])
            .rename(f"NDVI_{suffix}")
        )

        ndre = (
            image
            .normalizedDifference(["B8", "B5"])
            .rename(f"NDRE_{suffix}")
        )

        evi = (
            image
            .expression(
                "2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))",
                {
                    "NIR": image.select("B8"),
                    "RED": image.select("B4"),
                    "BLUE": image.select("B2"),
                }
            )
            .rename(f"EVI_{suffix}")
        )

        return image.addBands([ndvi, ndre, evi])

    def build_composites(self):
        print("Construyendo composites...")

        dates = self.build_dates()

        for suffix, date_range in dates.items():
            start_date, end_date = date_range

            composite = self.get_composite(
                start_date,
                end_date
            )

            self.composites[suffix] = self.add_indices(
                composite,
                suffix
            )

        print("Composites construidos correctamente")

    def build_stack(self):
        print("Construyendo stack de predicción...")

        bands = [
            "B2",
            "B3",
            "B4",
            "B5",
            "B8",
            "B11",
            "B12",
        ]

        self.stack = (
            self.composites["inv23"]
            .select(bands)
            .rename([b + "_inv23" for b in bands])

            .addBands(
                self.composites["pre23"]
                .select(bands)
                .rename([b + "_pre23" for b in bands])
            )

            .addBands(
                self.composites["flor23"]
                .select(bands)
                .rename([b + "_flor23" for b in bands])
            )

            .addBands(
                self.composites["ver23"]
                .select(bands)
                .rename([b + "_ver23" for b in bands])
            )

            .addBands(
                self.composites["oto23"]
                .select(bands)
                .rename([b + "_oto23" for b in bands])
            )

            .addBands(
                self.composites["inv23"]
                .select(["NDVI_inv23", "NDRE_inv23", "EVI_inv23"])
            )

            .addBands(
                self.composites["pre23"]
                .select(["NDVI_pre23", "NDRE_pre23", "EVI_pre23"])
            )

            .addBands(
                self.composites["flor23"]
                .select(["NDVI_flor23", "NDRE_flor23", "EVI_flor23"])
            )

            .addBands(
                self.composites["ver23"]
                .select(["NDVI_ver23", "NDRE_ver23", "EVI_ver23"])
            )

            .addBands(
                self.composites["oto23"]
                .select(["NDVI_oto23", "NDRE_oto23", "EVI_oto23"])
            )
            .toFloat()
        )

        print("Stack construido correctamente")

    def validate_stack(self):
        band_count = self.stack.bandNames().size().getInfo()
        band_names = self.stack.bandNames().getInfo()

        print("Cantidad de bandas:", band_count)
        print("Bandas:", band_names)

        if band_count != 50:
            raise ValueError(
                f"Se esperaban 50 bandas, pero existen {band_count}"
            )

    def export_stack(self):
        export_name = (
            f"{PREDICTION_STACK_EXPORT_PREFIX}_{self.season}"
        )

        print("Iniciando exportación...")

        task = ee.batch.Export.image.toDrive(
            image=self.stack,
            description=export_name,
            folder=PREDICTION_STACK_EXPORT_FOLDER,
            fileNamePrefix=export_name,
            region=self.roi,
            scale=S2_SCALE,
            maxPixels=1e13,
        )

        task.start()

        print("=======================================")
        print("EXPORTACIÓN INICIADA")
        print("Nombre:", export_name)
        print("Task ID:", task.id)
        print("=======================================")

        return task

    def run(self):
        self.initialize_earth_engine()
        self.load_roi()
        self.build_composites()
        self.build_stack()
        self.validate_stack()

        return self.export_stack()