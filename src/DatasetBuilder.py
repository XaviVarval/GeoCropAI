# ==========================================================
# BUILD_DATASET.PY
# DATASET MULTITEMPORAL
# CEREZO vs NO CEREZO
# ==========================================================

import ee

from config import *


class DatasetBuilder:

    def __init__(self):

        self.frutales = None
        self.aoi = None
        self.composites = {}
        self.stack = None
        self.frutales_pts = None
        self.samples = None

    def initialize_earth_engine(self):

        ee.Initialize(project=PROJECT_ID)

        print("Earth Engine conectado correctamente")

    def load_asset(self):

        print("Cargando asset...")

        self.frutales = ee.FeatureCollection(ASSET_ID)
        self.aoi = self.frutales.geometry()

        print("Asset cargado correctamente")

    def mask_s2(self, image):

        qa = image.select("QA60")

        cloud = 1 << 10
        cirrus = 1 << 11

        mask = (
            qa.bitwiseAnd(cloud).eq(0)
            .And(
                qa.bitwiseAnd(cirrus).eq(0)
            )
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
            .filterBounds(self.aoi)
            .filterDate(start_date, end_date)
            .filter(
                ee.Filter.lt(
                    "CLOUDY_PIXEL_PERCENTAGE",
                    S2_CLOUD_FILTER
                )
            )
            .map(self.mask_s2)
        )

        return (
            collection
            .median()
            .clip(self.aoi)
        )

    def add_indices(self, image, suffix):

        ndvi = (
            image.normalizedDifference(
                ["B8", "B4"]
            )
            .rename(f"NDVI_{suffix}")
        )

        ndre = (
            image.normalizedDifference(
                ["B8", "B5"]
            )
            .rename(f"NDRE_{suffix}")
        )

        evi = (
            image.expression(
                "2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))",
                {
                    "NIR": image.select("B8"),
                    "RED": image.select("B4"),
                    "BLUE": image.select("B2")
                }
            )
            .rename(f"EVI_{suffix}")
        )

        return image.addBands([
            ndvi,
            ndre,
            evi
        ])

    def build_composites(self):

        print("Construyendo composites...")

        self.composites = {
            "inv23": self.get_composite(
                "2023-06-01",
                "2023-07-31"
            ),
            "pre23": self.get_composite(
                "2023-08-01",
                "2023-09-15"
            ),
            "flor23": self.get_composite(
                "2023-10-01",
                "2023-11-15"
            ),
            "ver23": self.get_composite(
                "2023-12-01",
                "2024-01-31"
            ),
            "oto23": self.get_composite(
                "2024-03-01",
                "2024-04-30"
            ),
        }

        print("Calculando indices...")

        for suffix in list(self.composites.keys()):

            self.composites[suffix] = self.add_indices(
                self.composites[suffix],
                suffix
            )

    def build_stack(self):

        print("Construyendo stack...")

        bandas = [
            "B2",
            "B3",
            "B4",
            "B5",
            "B8",
            "B11",
            "B12"
        ]

        self.stack = (
            self.composites["inv23"]
            .select(bandas)
            .rename([b + "_inv23" for b in bandas])

            .addBands(
                self.composites["pre23"]
                .select(bandas)
                .rename([b + "_pre23" for b in bandas])
            )

            .addBands(
                self.composites["flor23"]
                .select(bandas)
                .rename([b + "_flor23" for b in bandas])
            )

            .addBands(
                self.composites["ver23"]
                .select(bandas)
                .rename([b + "_ver23" for b in bandas])
            )

            .addBands(
                self.composites["oto23"]
                .select(bandas)
                .rename([b + "_oto23" for b in bandas])
            )

            .addBands(
                self.composites["inv23"].select([
                    "NDVI_inv23",
                    "NDRE_inv23",
                    "EVI_inv23"
                ])
            )

            .addBands(
                self.composites["pre23"].select([
                    "NDVI_pre23",
                    "NDRE_pre23",
                    "EVI_pre23"
                ])
            )

            .addBands(
                self.composites["flor23"].select([
                    "NDVI_flor23",
                    "NDRE_flor23",
                    "EVI_flor23"
                ])
            )

            .addBands(
                self.composites["ver23"].select([
                    "NDVI_ver23",
                    "NDRE_ver23",
                    "EVI_ver23"
                ])
            )

            .addBands(
                self.composites["oto23"].select([
                    "NDVI_oto23",
                    "NDRE_oto23",
                    "EVI_oto23"
                ])
            )
        )

        print(
            "Numero de bandas:",
            self.stack.bandNames().size().getInfo()
        )

        print(
            self.stack.bandNames().getInfo()
        )

        print("Stack creado")

    def assign_labels(self):

        print("Asignando etiquetas binarias...")

        def set_class(feature):

            especie = ee.String(
                feature.get("ESPECIE")
            )

            clase = ee.Algorithms.If(
                especie.compareTo("CEREZO").eq(0),
                1,
                0
            )

            return (
                feature
                .set("clase", clase)
                .set(
                    "especie_original",
                    especie
                )
            )

        self.frutales = self.frutales.map(set_class)

    def generate_random_points(self):

        print("Generando puntos aleatorios...")

        def generar_puntos(feature):

            puntos = ee.FeatureCollection.randomPoints(
                region=feature.geometry(),
                points=PUNTOS_POR_PREDIO,
                seed=42
            )

            return puntos.map(
                lambda p: p.copyProperties(
                    feature,
                    [
                        "clase",
                        "especie_original"
                    ]
                )
            )

        self.frutales_pts = (
            self.frutales
            .map(generar_puntos)
            .flatten()
        )

        print("Puntos generados")

    def extract_samples(self):

        print("Extrayendo muestras...")

        self.samples = self.stack.sampleRegions(
            collection=self.frutales_pts,
            properties=[
                "clase",
                "especie_original"
            ],
            scale=S2_SCALE,
            geometries=False,
            tileScale=S2_TILE_SCALE
        )

    def export_dataset(self):

        print("Iniciando exportacion...")

        task = ee.batch.Export.table.toDrive(
            collection=self.samples,
            description=DATASET_EXPORT_DESCRIPTION,
            fileFormat="CSV"
        )

        task.start()

        print("=======================================")
        print("EXPORTACION INICIADA")
        print(DATASET_EXPORT_DESCRIPTION)
        print("=======================================")
        print("Task ID:", task.id)

        return task

    def run(self):

        self.initialize_earth_engine()
        self.load_asset()
        self.build_composites()
        self.build_stack()
        self.assign_labels()
        self.generate_random_points()
        self.extract_samples()

        return self.export_dataset()
