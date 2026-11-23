# Requisitos del sistema GeoCropAI

**Versión:** 1.0 · **Fecha:** 2026-11-20 · **Estado:** baseline de ingeniería

Este documento fija el alcance observable de GeoCrop Studio y sus herramientas
auxiliares. No declara certificación ni sustituye requisitos regulatorios de
una organización usuaria.

## Alcance y actores

- **Usuario:** crea proyectos, carga y administra datos, entrena/importa modelos,
  genera predicciones y evalúa resultados.
- **Administrador:** administra usuarios y configura el despliegue.
- **Google Earth Engine/Drive:** servicio externo al que cada usuario conecta
  su propia cuenta para crear datasets o exportar imágenes.
- **Operador del despliegue:** mantiene contenedores, credenciales y respaldos.

La aplicación principal es la SPA React de GeoCrop Studio con API FastAPI,
PostgreSQL/PostGIS y almacenamiento de archivos en volúmenes Docker. Streamlit y
las CLI Python son superficies complementarias. La arquitectura vigente está
descrita en [PROJECT_MAP.md](../PROJECT_MAP.md) y
[FLUJOS_INFRAESTRUCTURA_ACTUAL.md](../architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md).

## Requisitos funcionales

| ID | Requisito verificable |
| --- | --- |
| FR-01 | El usuario autenticado puede crear y seleccionar proyectos; los datos y operaciones respetan la membresía del proyecto. |
| FR-02 | El usuario puede cargar CSV, GeoJSON/SHP empaquetado, GeoTIFF individual y ZIP de teselas GeoTIFF; los ZIP pasan límites de expansión y validación antes de procesarse. |
| FR-03 | El sistema registra datasets, modelos, capas y trabajos en PostgreSQL; archivos grandes quedan en almacenamiento administrado, no como blobs de la base. |
| FR-04 | El usuario puede solicitar un dataset Sentinel‑2 de cerezo a GEE o exportar el stack anual de 50 bandas a Drive. |
| FR-05 | El usuario puede entrenar modelos binarios o multiclase compatibles, importar modelos portables y ejecutar predicciones con validación de esquema de bandas. |
| FR-06 | Los trabajos informan estado/progreso y permiten cancelación donde existe ejecución cooperativa. |
| FR-07 | La predicción terminada produce capas derivadas y un resumen; una corrida interrumpida debe terminar en estado `failed` o `cancelled`, no quedar `running` sin worker. |
| FR-08 | El usuario puede evaluar una predicción binaria contra etiquetas independientes y conservar o quitar el registro de evaluación. |
| FR-09 | El usuario puede inspeccionar, filtrar, renombrar, ordenar, activar/desactivar y eliminar capas según sus permisos. |
| FR-10 | GEE/Drive y servicios externos no deben recibir datos o credenciales de otro usuario/proyecto. |

## Requisitos de calidad y operación

| ID | Requisito |
| --- | --- |
| NFR-01 Seguridad | Acceso por sesión/API key, autorización por proyecto y validación de entrada en cada frontera. |
| NFR-02 Privacidad | Secretos, tokens OAuth, datasets, TIFF y modelos permanecen fuera del código público y se respaldan con controles de acceso. |
| NFR-03 Resiliencia | Un reinicio no puede dejar un job local sin estado terminal; trabajos GEE remotos se reconcilian con Earth Engine. |
| NFR-04 Memoria | Las cargas grandes se procesan por streaming/spool y las predicciones raster por ventanas. El límite TIFF y ZIP es configurable y debe caber en el almacenamiento y timeouts del despliegue. |
| NFR-05 Integridad geoespacial | El sistema valida CRS, grilla, bandas, NoData y cobertura antes de aceptar mosaicos o predicciones. |
| NFR-06 Reproducibilidad | Se conservan nombres de variables, parámetros, métricas, identidad de dataset/modelo y estado del job. |
| NFR-07 Mantenibilidad | La raíz canónica, el código legacy, las dependencias y las decisiones se identifican en documentación. |
| NFR-08 Observabilidad | Los errores y etapas de jobs son visibles para el usuario y quedan registrados sin incluir secretos. |
| NFR-09 Despliegue | Los puertos host se enlazan a loopback por defecto; la exposición externa es una decisión explícita del operador. |

Los topes del Compose de referencia son 3 GiB para GeoTIFF, 2 GiB para ZIP de
mosaico y 16 GiB descomprimidos. Son valores operativos, no promesas de
rendimiento: deben ajustarse a RAM, disco, proxy y concurrencia disponibles.
Los ZIP de shapefile tienen un máximo agregado independiente de 512 MiB
descomprimidos y 256 miembros por defecto.

## Supuestos y exclusiones actuales

- El perfil GEE de cerezo conserva 50 bandas estacionales; su idoneidad para
  otra especie requiere validación científica, aunque el sistema acepte modelos
  con otros esquemas.
- Los trabajos de entrenamiento y predicción usan tareas en proceso, no una
  cola durable. Un reinicio los interrumpe; no se reanudan automáticamente.
- La descarga desde Drive al navegador y la posterior carga TIFF/ZIP siguen
  siendo pasos manuales.
- Los endpoints de tendencias/perfiles históricos simulados no son evidencia
  científica ni se deben usar para decisiones productivas.
- El uso científico requiere ground truth independiente y evaluación espacial;
  las métricas de validación cruzada no garantizan generalización geográfica.

## Criterios de aceptación del baseline

1. Los jobs completados muestran estado terminal y enlace a los productos.
2. La cancelación no elimina ni altera la imagen de entrada.
3. Los límites de carga se aplican aunque el request se transmita sin
   `Content-Length`.
4. Los archivos ZIP no pueden escribir fuera del directorio de trabajo ni
   expandirse por encima de los límites configurados.
5. La predicción rechaza features requeridas ausentes y procesa el raster por
   ventanas.
6. Los cambios de código pasan la verificación automatizada y manual definida
   por el release; véase el runbook y el registro de auditoría.
