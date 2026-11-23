"""
Regenera/amplía el dataset de entrenamiento del modelo Random Forest
multitemporal contra un asset propio de Google Earth Engine.

Adaptado de modelo_Vargas/01_build_dataset_aumentodataset.py, reutilizando
la lógica compartida de src/data/gee_common.py (mismos composites estacionales
y nombres de columna que produce src/data/gee_enricher.py en inferencia).

Uso:
    python -m scripts.build_training_dataset \
        --project-id mi-proyecto-gcp \
        --asset-id projects/mi-proyecto-gcp/assets/MI_CATASTRO \
        --reference-year 2023 \
        --output dataset_cerezo.csv

El asset GEE debe ser un FeatureCollection con una columna "ESPECIE" (o el
nombre indicado en --species-column) que identifique cada predio.

Esta herramienta es de mantenimiento — no es parte del flujo de inferencia
en vivo (eso lo cubre src/data/gee_enricher.py), solo sirve para reentrenar
el modelo con un dataset propio en el futuro.
"""

from __future__ import annotations

import argparse

from src.data.gee_common import build_multitemporal_stack


def build_dataset(
    project_id: str,
    asset_id: str,
    reference_year: int,
    feature_suffix: str | None,
    species_column: str,
    cherry_label: str,
    points_per_parcel: int,
    output_description: str,
    seed: int = 42,
):
    import ee

    ee.Initialize(project=project_id)
    print("Earth Engine conectado correctamente")

    parcelas = ee.FeatureCollection(asset_id)
    aoi = parcelas.geometry()
    print(f"Asset cargado: {asset_id}")

    stack, feature_names = build_multitemporal_stack(
        aoi, reference_year, feature_suffix=feature_suffix
    )
    print(f"Stack construido: {len(feature_names)} features")

    def set_class(feature):
        especie = ee.String(feature.get(species_column))
        clase = ee.Algorithms.If(especie.compareTo(cherry_label).eq(0), 1, 0)
        return feature.set("clase", clase).set("especie_original", especie)

    parcelas = parcelas.map(set_class)

    def generar_puntos(feature):
        puntos = ee.FeatureCollection.randomPoints(
            region=feature.geometry(), points=points_per_parcel, seed=seed
        )
        return puntos.map(
            lambda p: p.copyProperties(feature, ["clase", "especie_original"])
        )

    puntos = parcelas.map(generar_puntos).flatten()
    print("Puntos de muestreo generados")

    samples = stack.sampleRegions(
        collection=puntos,
        properties=["clase", "especie_original"],
        scale=10,
        geometries=False,
        tileScale=8,
    )

    task = ee.batch.Export.table.toDrive(
        collection=samples,
        description=output_description,
        fileFormat="CSV",
    )
    task.start()
    print(f"Exportación iniciada: {output_description} (task id: {task.id})")
    print("Descargar el CSV resultante de Google Drive y copiarlo a data/raw/ "
          "cuando la tarea termine, luego entrenar con: python -m src.models.train")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Construye/exporta el dataset multitemporal de entrenamiento desde GEE."
    )
    parser.add_argument("--project-id", required=True, help="Proyecto de Google Cloud con Earth Engine habilitado")
    parser.add_argument("--asset-id", required=True, help="ee.FeatureCollection con los predios catastrados")
    parser.add_argument("--reference-year", type=int, required=True, help="Año del ciclo agrícola (inv→oto)")
    parser.add_argument("--feature-suffix", default=None, help="Sufijo de columnas (default: derivado del año)")
    parser.add_argument("--species-column", default="ESPECIE")
    parser.add_argument("--cherry-label", default="CEREZO")
    parser.add_argument("--points-per-parcel", type=int, default=17)
    parser.add_argument("--output", dest="output_description", required=True)

    args = parser.parse_args()
    build_dataset(
        project_id=args.project_id,
        asset_id=args.asset_id,
        reference_year=args.reference_year,
        feature_suffix=args.feature_suffix,
        species_column=args.species_column,
        cherry_label=args.cherry_label,
        points_per_parcel=args.points_per_parcel,
        output_description=args.output_description,
    )
