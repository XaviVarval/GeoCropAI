# ==========================================================
# SPATIAL_VALIDATION.PY
# GeoCropAI Framework
# Validacion espacial
# Release 2.3.1
# ==========================================================

import json
from datetime import datetime

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, rasterize

from config import *


# ==========================================================
# SPATIAL VALIDATOR
# ==========================================================

class SpatialValidator:

    # ======================================================
    # CONSTRUCTOR
    # ======================================================

    def __init__(self):

        self.band_count = None

        self.prediction = PREDICTION_OUTPUT
        self.ground_truth = GROUND_TRUTH_FILE
        self.threshold_file = ACTIVE_THRESHOLD_FILE

        self.threshold = None
        self.raster = None
        self.profile = None
        self.transform = None
        self.crs_raster = None
        self.width = None
        self.height = None
        self.bounds = None
        self.resolution = None
        self.gdf = None
        self.gdf_original = None
        self.crs_vector = None
        self.nodata = None

        # Raster Ground Truth
        self.ground_truth_raster = None

        # Raster binario de prediccion
        self.prediction_binary = None

        # Matriz de confusion
        self.tp = None
        self.fp = None
        self.fn = None
        self.tn = None

        self.confusion = {}
        self.metrics = {}
        self.areas = {}
        self.validation_summary = {}

        # Tablas exportables
        self.validation_metrics_table = None
        self.confusion_matrix_table = None
        self.polygon_statistics_table = None

    # ======================================================
    # VALIDAR ENTRADAS
    # ======================================================

    def validate_inputs(self):

        print("=" * 60)
        print("VALIDACION ESPACIAL")
        print("=" * 60)

        if not self.prediction.exists():
            raise FileNotFoundError(
                f"\nNo existe el raster:\n{self.prediction}"
            )

        if not self.ground_truth.exists():
            raise FileNotFoundError(
                f"\nNo existe el Ground Truth:\n{self.ground_truth}"
            )

        if not self.threshold_file.exists():
            raise FileNotFoundError(
                f"\nNo existe el threshold:\n{self.threshold_file}"
            )

        print("\nArchivos encontrados correctamente.")

    # ======================================================
    # CARGAR THRESHOLD
    # ======================================================

    def load_threshold(self):

        print("\nCargando threshold...")

        self.threshold = joblib.load(
            self.threshold_file
        )

        print(f"Threshold : {self.threshold:.2f}")

    # ======================================================
    # CARGAR RASTER
    # ======================================================

    def load_prediction(self):

        print("\nCargando raster...")

        with rasterio.open(self.prediction) as src:
            self.profile = src.profile
            self.transform = src.transform
            self.crs_raster = src.crs
            self.band_count = src.count
            self.width = src.width
            self.height = src.height
            self.bounds = src.bounds
            self.resolution = src.res
            self.raster = src.read(1)
            self.nodata = src.nodata

        print("Raster cargado correctamente.")

    # ======================================================
    # CARGAR GROUND TRUTH
    # ======================================================

    def load_ground_truth(self):

        print("\nCargando Ground Truth...")

        self.gdf = gpd.read_file(
            self.ground_truth
        )

        self.gdf_original = self.gdf.copy()

        if self.gdf.crs and not self.gdf.crs.is_geographic:
            self.gdf["geometry_area_m2"] = self.gdf.geometry.area.astype(float)
        else:
            self.gdf["geometry_area_m2"] = np.nan

        self.gdf["geometry_area_ha"] = (
            self.gdf["geometry_area_m2"] / M2_TO_HA
        )

        self.crs_vector = self.gdf.crs

        print("Ground Truth cargado correctamente.")

    # ======================================================
    # VALIDAR CRS
    # ======================================================

    def validate_crs(self):

        print("\nVerificando sistema de coordenadas...")

        if self.crs_raster is None:
            raise ValueError("El raster no posee CRS.")

        if self.crs_vector is None:
            raise ValueError("El Ground Truth no posee CRS.")

        if self.crs_raster != self.crs_vector:
            print("\nCRS diferentes detectados.")
            print(f"Raster : {self.crs_raster}")
            print(f"Vector : {self.crs_vector}")
            print("\nReproyectando Ground Truth...")

            self.gdf = self.gdf.to_crs(self.crs_raster)

            if not self.gdf.crs.is_geographic:

                self.gdf["geometry_area_m2"] = (
                    self.gdf.geometry.area.astype(float)
                )

                self.gdf["geometry_area_ha"] = (
                    self.gdf["geometry_area_m2"] / M2_TO_HA
                )

            
            self.crs_vector = self.gdf.crs

            print("Ground Truth reproyectado correctamente.")

        else:
            print("\nNo fue necesario reproyectar el Ground Truth.")

        print()
        print(f"Raster CRS : {self.crs_raster}")
        print(f"Vector CRS : {self.crs_vector}")
        print()
        print("CRS compatibles.")

    # ==========================================================
    # UTILIDADES DE RESOLUCION
    # ==========================================================

    def get_pixel_area(self):

        return float(PIXEL_AREA_DEFAULT)

    def get_resolution_label(self):

        pixel_area = self.get_pixel_area()

        pixel_size = int(np.sqrt(pixel_area))

        return f"{pixel_size} x {pixel_size} m"


    # ==========================================================
    # RASTERIZAR GROUND TRUTH
    # ==========================================================

    def rasterize_ground_truth(self):

        print("\nRasterizando Ground Truth...")

        geometries = [
            (geom, 1)
            for geom in self.gdf.geometry
            if geom is not None and not geom.is_empty
        ]

        self.ground_truth_raster = rasterize(
            geometries,
            out_shape=(self.height, self.width),
            transform=self.transform,
            fill=0,
            all_touched=False,
            dtype="uint8"
        )

        print("Ground Truth rasterizado correctamente.")

    # ==========================================================
    # EXPORTAR GROUND TRUTH RASTER
    # ==========================================================

    def export_ground_truth_raster(self):

        print("\nExportando Ground Truth raster...")

        profile = self.profile.copy()
        profile.update(
            dtype="uint8",
            count=1,
            compress="lzw"
        )

        with rasterio.open(
            GROUND_TRUTH_RASTER,
            "w",
            **profile
        ) as dst:
            dst.write(self.ground_truth_raster, 1)

        print("Raster exportado correctamente.")

    # ==========================================================
    # CONSTRUIR MATRIZ DE CONFUSION ESPACIAL
    # ==========================================================

    def build_spatial_confusion_matrix(self):

        print("\nConstruyendo matriz de confusion...")

        self.prediction_binary = (
            self.raster >= self.threshold
        ).astype("uint8")

        self.tp = (
            (self.prediction_binary == 1)
            &
            (self.ground_truth_raster == 1)
        ).sum()

        self.fp = (
            (self.prediction_binary == 1)
            &
            (self.ground_truth_raster == 0)
        ).sum()

        self.fn = (
            (self.prediction_binary == 0)
            &
            (self.ground_truth_raster == 1)
        ).sum()

        self.tn = (
            (self.prediction_binary == 0)
            &
            (self.ground_truth_raster == 0)
        ).sum()

        self.confusion = {
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tn": int(self.tn)
        }

        print("Matriz de confusion construida correctamente.")

    # ==========================================================
    # CALCULAR METRICAS
    # ==========================================================

    def calculate_metrics(self):

        print("\nCalculando metricas...")

        tp = self.confusion["tp"]
        fp = self.confusion["fp"]
        fn = self.confusion["fn"]
        tn = self.confusion["tn"]

        total = tp + fp + fn + tn

        if total != self.width * self.height:
            raise ValueError(
                "La matriz de confusion no coincide con el tamano del raster."
            )

        accuracy = (tp + tn) / total
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        specificity = tn / (tn + fp) if (tn + fp) else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0
        )

        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0

        dice = (
            2 * tp / (2 * tp + fp + fn)
            if (2 * tp + fp + fn)
            else 0
        )

        balanced_accuracy = (recall + specificity) / 2

        self.metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "balanced_accuracy": balanced_accuracy,
            "f1": f1,
            "iou": iou,
            "dice": dice
        }

        print("Metricas calculadas correctamente.")

    # ==========================================================
    # CALCULAR AREAS
    # ==========================================================

    def calculate_areas(self):

        print("\nCalculando areas...")

        pixel_area = self.get_pixel_area()
        gt_pixels = self.confusion["tp"] + self.confusion["fn"]
        pred_pixels = self.confusion["tp"] + self.confusion["fp"]

        self.areas = {
            "pixel_area_m2": pixel_area,
            "ground_truth_m2": gt_pixels * pixel_area,
            "prediction_m2": pred_pixels * pixel_area,
            "tp_m2": self.confusion["tp"] * pixel_area,
            "fp_m2": self.confusion["fp"] * pixel_area,
            "fn_m2": self.confusion["fn"] * pixel_area,
            "ground_truth_ha": (gt_pixels * pixel_area) / M2_TO_HA,
            "prediction_ha": (pred_pixels * pixel_area) / M2_TO_HA,
            "tp_ha": (self.confusion["tp"] * pixel_area) / M2_TO_HA,
            "fp_ha": (self.confusion["fp"] * pixel_area) / M2_TO_HA,
            "fn_ha": (self.confusion["fn"] * pixel_area) / M2_TO_HA,
        }

        self.areas["difference_ha"] = (
            self.areas["prediction_ha"] - self.areas["ground_truth_ha"]
        )

        self.areas["difference_percent"] = (
            self.areas["difference_ha"] / self.areas["ground_truth_ha"] * 100
            if self.areas["ground_truth_ha"] > 0
            else 0
        )

        print("Areas calculadas correctamente.")

    # ==========================================================
    # CREAR RESUMEN DE VALIDACION
    # ==========================================================

    def create_validation_summary(self):

        self.validation_summary = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "framework": FRAMEWORK_NAME,
            "framework_version": FRAMEWORK_VERSION,
            "predictor_version": PREDICTOR_VERSION,
            "validation_version": VALIDATION_VERSION,
            "crop": CROP,
            "algorithm": ACTIVE_MODEL_ALGORITHM,
            "model": ACTIVE_MODEL_FILE.name,
            "threshold": round(float(self.threshold), 2),
            "prediction_raster": self.prediction.name,
            "ground_truth": self.ground_truth.name,
            "width": self.width,
            "height": self.height,
            "pixel_area_m2": self.areas["pixel_area_m2"],
            "bands": self.band_count,
            "crs": str(self.crs_raster),
            "resolution": self.get_resolution_label(),
            "dataset": {
                "polygons": len(self.gdf),
                "attributes": len(self.gdf.columns)
            },
            "areas": self.areas,
            "metrics": self.metrics,
            "confusion_matrix": self.confusion,
            "outputs": {

                "validation_summary_txt":
                    VALIDATION_SUMMARY_TXT.name,

                "validation_summary_json":
                    VALIDATION_SUMMARY_JSON.name,

                "validation_metrics_csv":
                    VALIDATION_METRICS_CSV.name,

                "confusion_matrix_csv":
                    CONFUSION_MATRIX_CSV.name,

                "polygon_statistics_csv":
                    POLYGON_STATS_FILE.name

            }
        }

        print("Resumen creado correctamente.")

    # ==========================================================
    # TABLA DE METRICAS
    # ==========================================================

    def create_validation_metrics_table(self):

        print("\nConstruyendo tabla de metricas...")

        metrics_row = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "framework": FRAMEWORK_NAME,
            "framework_version": FRAMEWORK_VERSION,
            "validation_version": VALIDATION_VERSION,
            "crop": CROP,
            "algorithm": ACTIVE_MODEL_ALGORITHM,
            "model": ACTIVE_MODEL_FILE.name,
            "threshold": float(self.threshold),
            "prediction_raster": self.prediction.name,
            "ground_truth": self.ground_truth.name,
            "width": int(self.width),
            "height": int(self.height),
            "bands": int(self.band_count),
            "crs": str(self.crs_raster),
            "resolution": self.get_resolution_label(),
            "pixel_area_m2": float(self.areas["pixel_area_m2"]),
            "polygons": int(len(self.gdf)),
        }

        metrics_row.update(
            {key: float(value) for key, value in self.metrics.items()}
        )
        metrics_row.update(
            {key: float(value) for key, value in self.areas.items()}
        )

        self.validation_metrics_table = pd.DataFrame([metrics_row])

        print("Tabla de metricas construida correctamente.")

    # ==========================================================
    # TABLA DE MATRIZ DE CONFUSION
    # ==========================================================

    def create_confusion_matrix_table(self):

        print("\nConstruyendo tabla de matriz de confusion...")

        tp = int(self.confusion["tp"])
        fp = int(self.confusion["fp"])
        fn = int(self.confusion["fn"])
        tn = int(self.confusion["tn"])

        self.confusion_matrix_table = pd.DataFrame(
            [
                {
                    "actual_class": "No Cerezo",
                    "predicted_no_cerezo": tn,
                    "predicted_cerezo": fp,
                    "total": tn + fp,
                },
                {
                    "actual_class": "Cerezo",
                    "predicted_no_cerezo": fn,
                    "predicted_cerezo": tp,
                    "total": fn + tp,
                },
                {
                    "actual_class": "Total",
                    "predicted_no_cerezo": tn + fn,
                    "predicted_cerezo": fp + tp,
                    "total": tn + fp + fn + tp,
                },
            ]
        )

        print("Tabla de matriz de confusion construida correctamente.")

    # ==========================================================
    # CALCULAR ESTADÍSTICAS DE UN POLÍGONO
    # ==========================================================

    def calculate_polygon_statistics(self, row, polygon_id):

        geometry = row.geometry

        if geometry is None or geometry.is_empty:
            return None

        mask = geometry_mask(
            [geometry],
            out_shape=(self.height, self.width),
            transform=self.transform,
            invert=True
        )

        gt = self.ground_truth_raster[mask] == 1

        pred = self.prediction_binary[mask] == 1

        gt_pixels = int(gt.sum())

        predicted_pixels = int(pred.sum())

        tp_pixels = int(np.logical_and(gt, pred).sum())

        fn_pixels = int(np.logical_and(gt, ~pred).sum())

        pixel_area = self.get_pixel_area()

        tp_area_ha = tp_pixels * pixel_area / M2_TO_HA

        fn_area_ha = fn_pixels * pixel_area / M2_TO_HA

        prediction_area_ha = (
            predicted_pixels * pixel_area
        ) / M2_TO_HA

        coverage = (
            tp_pixels / gt_pixels * 100
            if gt_pixels > 0 else 0
        )

        omission = (
            fn_pixels / gt_pixels * 100
            if gt_pixels > 0 else 0
        )

        return {

            "polygon_uuid": f"POLY_{polygon_id+1:05d}",

            "polygon_id": polygon_id + 1,

            "species": row.get("ESPECIE", ""),

            "planting_year": row.get("ANO_PLANT", ""),

            "declared_area_ha": row.get("SUP_FRUTAL", np.nan),

            "geometry_area_ha": row.get("geometry_area_ha", np.nan),

            "gt_pixels": gt_pixels,

            "predicted_pixels": predicted_pixels,

            "tp_pixels": tp_pixels,

            "fn_pixels": fn_pixels,

            "prediction_area_ha": prediction_area_ha,

            "coverage_percent": coverage,

            "omission_percent": omission,

            "framework_version": FRAMEWORK_VERSION,

            "validation_version": VALIDATION_VERSION

        }

    # ==========================================================
    # CONSTRUIR TABLA DE ESTADÍSTICAS POR POLÍGONO
    # ==========================================================

    def create_polygon_statistics_table(self):

        print("\nConstruyendo estadísticas por polígono...")

        polygon_rows = []

        gdf = self.gdf.reset_index(drop=True)

        for polygon_id, row in gdf.iterrows():

            stats = self.calculate_polygon_statistics(
                row,
                polygon_id
            )

            if stats is not None:

                polygon_rows.append(stats)

        self.polygon_statistics_table = pd.DataFrame(
            polygon_rows
        )

        print(
            f"Polígonos procesados : "
            f"{len(self.polygon_statistics_table):,}"
        )

        print(
            "Estadísticas por polígono construidas correctamente."
        )

    # ==========================================================
    # EXPORTAR RESUMEN TXT
    # ==========================================================

    def save_validation_summary_txt(self):

        print("\nExportando resumen TXT...")

        with open(
            VALIDATION_SUMMARY_TXT,
            "w",
            encoding="utf-8"
        ) as f:
            f.write("=" * 60 + "\n")
            f.write("GeoCropAI Validation Summary\n")
            f.write("=" * 60 + "\n\n")
            f.write(
                f"Fecha                : "
                f"{datetime.now():%Y-%m-%d %H:%M:%S}\n"
            )
            f.write(
                f"Framework            : "
                f"{self.validation_summary['framework']}\n"
            )
            f.write(
                f"Version              : "
                f"{self.validation_summary['framework_version']}\n"
            )
            f.write(
                f"Modelo               : "
                f"{self.validation_summary['model']}\n"
            )
            f.write(
                f"Cultivo              : "
                f"{self.validation_summary['crop']}\n"
            )
            f.write(
                f"Algoritmo            : "
                f"{self.validation_summary['algorithm']}\n"
            )
            f.write(
                f"Threshold            : "
                f"{self.validation_summary['threshold']:.2f}\n"
            )
            f.write(
                f"Raster               : "
                f"{self.validation_summary['prediction_raster']}\n"
            )
            f.write(
                f"Ground Truth         : "
                f"{self.validation_summary['ground_truth']}\n"
            )
            f.write("\n")
            f.write("-" * 60 + "\n")
            f.write("AREAS\n")
            f.write("-" * 60 + "\n\n")
            f.write(
                f"Ground Truth         : "
                f"{self.areas['ground_truth_ha']:,.2f} ha\n"
            )
            f.write(
                f"Prediccion           : "
                f"{self.areas['prediction_ha']:,.2f} ha\n"
            )
            f.write(
                f"Verdaderos Positivos : "
                f"{self.areas['tp_ha']:,.2f} ha\n"
            )
            f.write(
                f"Falsos Positivos     : "
                f"{self.areas['fp_ha']:,.2f} ha\n"
            )
            f.write(
                f"Falsos Negativos     : "
                f"{self.areas['fn_ha']:,.2f} ha\n"
            )
            f.write("\n")
            f.write(
                f"Diferencia           : "
                f"{self.areas['difference_ha']:+,.2f} ha\n"
            )

            if self.areas["difference_percent"] >= 0:
                f.write(
                    f"Sobreestimacion      : "
                    f"{self.areas['difference_percent']:+.2f} %\n"
                )
            else:
                f.write(
                    f"Subestimacion        : "
                    f"{self.areas['difference_percent']:+.2f} %\n"
                )

            f.write("\n")
            f.write("-" * 60 + "\n")
            f.write("METRICAS\n")
            f.write("-" * 60 + "\n\n")
            f.write(f"Accuracy             : {self.metrics['accuracy']*100:.2f} %\n")
            f.write(f"Precision            : {self.metrics['precision']*100:.2f} %\n")
            f.write(f"Recall               : {self.metrics['recall']*100:.2f} %\n")
            f.write(f"Specificity          : {self.metrics['specificity']*100:.2f} %\n")
            f.write(f"Balanced Accuracy    : {self.metrics['balanced_accuracy']*100:.2f} %\n")
            f.write(f"F1 Score             : {self.metrics['f1']:.4f}\n")
            f.write(f"IoU                  : {self.metrics['iou']:.4f}\n")
            f.write(f"Dice                 : {self.metrics['dice']:.4f}\n\n")
            f.write("-" * 60 + "\n")
            f.write("MATRIZ DE CONFUSION\n")
            f.write("-" * 60 + "\n\n")
            f.write(f"TP                   : {self.confusion['tp']:,}\n")
            f.write(f"FP                   : {self.confusion['fp']:,}\n")
            f.write(f"FN                   : {self.confusion['fn']:,}\n")
            f.write(f"TN                   : {self.confusion['tn']:,}\n")

        print()
        print("Resumen TXT exportado:")
        print(VALIDATION_SUMMARY_TXT)

    # ==========================================================
    # EXPORTAR RESUMEN JSON
    # ==========================================================

    def save_validation_summary_json(self):

        print("\nExportando resumen JSON...")

        with open(
            VALIDATION_SUMMARY_JSON,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                self.validation_summary,
                f,
                indent=4,
                ensure_ascii=False
            )

        print()
        print("Resumen JSON exportado:")
        print(VALIDATION_SUMMARY_JSON)

    # ==========================================================
    # EXPORTAR CSV
    # ==========================================================

    def save_validation_metrics_csv(self):

        print("\nExportando validation_metrics.csv...")

        self.validation_metrics_table.to_csv(
            VALIDATION_METRICS_CSV,
            index=False
        )

        print(VALIDATION_METRICS_CSV)

    def save_confusion_matrix_csv(self):

        print("\nExportando confusion_matrix.csv...")

        self.confusion_matrix_table.to_csv(
            CONFUSION_MATRIX_CSV,
            index=False
        )

        print(CONFUSION_MATRIX_CSV)

    # ==========================================================
    # EXPORTAR ESTADÍSTICAS POR POLÍGONO
    # ==========================================================

    def save_polygon_statistics_csv(self):

        if self.polygon_statistics_table is None:

            raise RuntimeError(
                "No existen estadísticas por polígono para exportar."
            )

        print("\nExportando polygon_statistics.csv...")

        self.polygon_statistics_table.to_csv(
            POLYGON_STATS_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"\nCSV exportado:\n{POLYGON_STATS_FILE}")

    # ======================================================
    # RESUMEN
    # ======================================================

    def print_summary(self):

        print("\n" + "=" * 60)
        print("RESUMEN DE VALIDACION")
        print("=" * 60)

        print(f"Raster              : {self.prediction.name}")
        print(f"Ground Truth        : {self.ground_truth.name}")
        print(f"Threshold           : {self.threshold:.2f}")
        print()
        print(f"Dimensiones raster  : {self.width} x {self.height}")
        print(f"Bandas raster       : {self.band_count}")
        print(f"Resolucion espacial : {self.get_resolution_label()}")
        print(f"Area por pixel      : {self.areas['pixel_area_m2']:.0f} m2")
        print(f"Raster CRS          : {self.crs_raster}")
        print(f"Vector CRS          : {self.crs_vector}")
        print()
        print(f"Poligonos           : {len(self.gdf):,}")
        print(f"Campos              : {len(self.gdf.columns)}")
        print()
        print("Bounding Box Raster")
        print(self.bounds)
        print()
        print("Columnas disponibles")

        for campo in self.gdf.columns:
            print(f"   - {campo}")

        print()
        print("-" * 60)
        print("AREAS")
        print("-" * 60)
        print(f"Ground Truth        : {self.areas['ground_truth_ha']:,.2f} ha")
        print(f"Prediccion          : {self.areas['prediction_ha']:,.2f} ha")
        print(f"Verdaderos Positivos: {self.areas['tp_ha']:,.2f} ha")
        print(f"Falsos Positivos    : {self.areas['fp_ha']:,.2f} ha")
        print(f"Falsos Negativos    : {self.areas['fn_ha']:,.2f} ha")
        print()
        print(f"Diferencia          : {self.areas['difference_ha']:+,.2f} ha")

        if self.areas["difference_percent"] >= 0:
            print(
                f"Sobreestimacion     : "
                f"{self.areas['difference_percent']:+.2f} %"
            )
        else:
            print(
                f"Subestimacion       : "
                f"{self.areas['difference_percent']:+.2f} %"
            )

        print()
        print("-" * 60)
        print("METRICAS")
        print("-" * 60)
        print(f"Accuracy           : {self.metrics['accuracy']*100:.2f} %")
        print(f"Precision          : {self.metrics['precision']*100:.2f} %")
        print(f"Recall             : {self.metrics['recall']*100:.2f} %")
        print(f"Specificity        : {self.metrics['specificity']*100:.2f} %")
        print(f"Balanced Accuracy  : {self.metrics['balanced_accuracy']*100:.2f} %")
        print(f"F1 Score           : {self.metrics['f1']:.4f}")
        print(f"IoU                : {self.metrics['iou']:.4f}")
        print(f"Dice               : {self.metrics['dice']:.4f}")
        print("=" * 60)

    # ======================================================
    # EJECUCION
    # ======================================================

    def run(self):

        self.validate_inputs()
        self.load_threshold()
        self.load_prediction()
        self.load_ground_truth()
        self.validate_crs()
        self.rasterize_ground_truth()
        self.export_ground_truth_raster()
        self.build_spatial_confusion_matrix()
        self.calculate_metrics()
        self.calculate_areas()
        self.create_validation_metrics_table()
        self.create_validation_summary()
        self.create_confusion_matrix_table()
        self.create_polygon_statistics_table()
        self.save_validation_summary_txt()
        self.save_validation_summary_json()
        self.save_validation_metrics_csv()
        self.save_confusion_matrix_csv()
        self.save_polygon_statistics_csv()
        self.print_summary()

        print("\n" + "=" * 60)
        print("VALIDACION ESPACIAL FINALIZADA")
        print("=" * 60)
        print(f"Raster validado     : {self.prediction.name}")
        print(f"Ground Truth        : {self.ground_truth.name}")
        print(f"Threshold           : {self.threshold:.2f}")
        print()
        print(f"Raster exportado    : {GROUND_TRUTH_RASTER.name}")
        print(f"CSV metricas        : {VALIDATION_METRICS_CSV.name}")
        print(f"CSV confusion       : {CONFUSION_MATRIX_CSV.name}")
        print(f"CSV poligonos       : {POLYGON_STATS_FILE.name}")
        print()
        print("Matriz de confusion")
        print(f"TP : {self.confusion['tp']:,}")
        print(f"FP : {self.confusion['fp']:,}")
        print(f"FN : {self.confusion['fn']:,}")
        print(f"TN : {self.confusion['tn']:,}")
        print()
        print(
            f"Resumen generado    : "
            f"{len(self.validation_summary)} secciones"
        )
        print("=" * 60)
        print()
        print(f"Area Ground Truth   : {self.areas['ground_truth_ha']:,.2f} ha")
        print(f"Area Detectada      : {self.areas['prediction_ha']:,.2f} ha")


# ==========================================================
# MAIN
# ==========================================================

def main():

    validator = SpatialValidator()
    validator.run()


# ==========================================================
# EJECUCION DIRECTA
# ==========================================================

if __name__ == "__main__":

    main()
