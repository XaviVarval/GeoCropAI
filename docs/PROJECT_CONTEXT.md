# GeoCropAI - Contexto vigente

Actualizado: 2026-11-19

GeoCropAI incluye GeoCrop Studio, una aplicación web para proyectos
geoespaciales de detección de cerezo. Permite cargar capas, CSV y GeoTIFF;
solicitar a Earth Engine el dataset o el composite anual de 50 bandas, elegir
una salida automática o intentar un GeoTIFF COG único; entrenar modelos y
ejecutar predicciones raster con resultados GIS.

## Flujo actual

```text
web React -> API FastAPI -> PostgreSQL/PostGIS
                         -> trabajos GEE/OAuth por usuario
                         -> entrenamiento y predicción raster
                         -> capas y artefactos en volúmenes Docker
                         -> model-importer aislado para .pkl de confianza
```

Para despliegue y componentes vigentes, consulta el
[mapa canónico](PROJECT_MAP.md) y los
[flujos actuales de infraestructura](architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md).

## Alcance Cerezo

- GEE conserva las cinco ventanas estacionales y las 50 variables del contrato
  actual de Cerezo.
- Las imágenes grandes se exportan al Drive de la cuenta Google conectada.
- La exportación puede quedar como un TIFF o varias teselas. GeoCrop no genera
  un ZIP ni importa el archivo desde Drive: el usuario descarga el TIFF, o
  agrupa las teselas de una misma tarea en un ZIP para cargarlas como mosaico.
- El usuario también puede cargar su propio CSV o GeoTIFF; conectarse a GEE no
  es requisito para entrenar o predecir con esos archivos.
- La cuenta OAuth y el proyecto Cloud se configuran por usuario/proyecto. Los
  permisos y cuotas pertenecen a Google y al proyecto seleccionado.
- Studio permite subir `.pkl` o `.zip` portable. Los `.pkl` se convierten fuera
  de la API y sin red; solo el ZIP portable validado se conserva como modelo
  importado. El contrato actual requiere clasificación binaria y 50 variables.
- La API confirma la cancelación de predicciones en el job y el worker raster
  comprueba la señal en puntos seguros. Las predicciones terminadas se pueden
  eliminar con sus salidas, preservando el raster de entrada.

## Componentes Python que se mantienen

El framework CLI sigue disponible para entrenamiento, inferencia, validación
espacial y procesamiento GIS fuera de la interfaz. Su mapa funcional está en
[FUNCTIONAL_MAP.md](FUNCTIONAL_MAP.md); la vectorización V2 describe ese
subsistema, no la arquitectura web completa.

geocropai_vendor/ también se conserva: Docker lo monta y algunas herramientas
lo invocan como subproceso aislado. No se debe clasificar completo como legacy.

## Datos y documentación

data/, datasets/, modelos/, resultados/, stacks/ y ground_truth/
contienen datos o artefactos; se conservan en sus ubicaciones porque incluyen
fuentes de usuario, referencias de evaluación o semillas del bootstrap.
La única carpeta física de archivo es `legacy/`; contiene el código retirado,
respaldos, cachés, historiales y manuales previos. Compose lee sus checkpoints
como semilla opcional y monta el paquete Python para compatibilidad de pruebas
en solo lectura. `../GeoCrop_Boveda/` es la bóveda vigente de conocimiento del usuario.
La clasificación completa está en [PROJECT_MAP.md](PROJECT_MAP.md) y
[ROOT_INVENTORY.md](ROOT_INVENTORY.md).
