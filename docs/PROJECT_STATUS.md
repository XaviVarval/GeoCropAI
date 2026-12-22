# Estado actual de GeoCropAI

Actualizado: 2026-12-22

## Actualización: TESSERA y cerezo

Studio detecta automáticamente un dataset enriquecido con TESSERA y manifiesto verificado al entrenar. La casilla espacial de GEE solo agrega identificadores y coordenadas; la obtención de embeddings para entrenamiento sigue siendo un paso separado. Para predecir con un modelo combinado, la API descarga TESSERA y lo alinea automáticamente con el raster Sentinel. Una prueba real produjo probabilidad, máscara y polígonos con 188 variables; esto verifica el proceso técnico, no su precisión en una zona independiente. Ver [resultado y limitaciones](research/TESSERA_PREDICCION_AUTOMATICA_2026-12-22.md).

El módulo de investigación Cannabis existe en Studio, pero su detector satelital aún no está validado. Las notas históricas siguientes conservan el estado de sus respectivas fechas.

## Producto

GeoCrop Studio es la interfaz web principal. Docker Compose inicia la SPA React,
la API FastAPI, PostgreSQL/PostGIS, el dashboard Streamlit auxiliar, MLflow,
el conversor aislado `model-importer` y el bootstrap de datos/modelos.

La plataforma operacional se enfoca en detección de cerezo. GEE ofrece el
perfil Sentinel-2 de 50 bandas y otro experimental Sentinel-2 + Sentinel-1 de
60 variables. El usuario puede cargar su propio CSV o GeoTIFF para entrenar y predecir.

## Rutas vigentes

- Interfaz: web/ y web/Dockerfile.
- API y trabajos Studio: src/api/; entrada src/api/main.py.
- GEE, OAuth, CSV y exportación Drive: src/data/gee_oauth.py,
  src/data/gee_studio.py y src/data/gee_common.py.
- Entrenamiento/predicción Studio: src/models/ y src/api/routes/studio.py.
- Persistencia: Postgres/PostGIS, migraciones en db/ y volúmenes Docker.
- Framework CLI complementario: entrypoints Python de raíz y módulos src/.
- Framework vendorizado: geocropai_vendor/, ejecutado en subprocesos donde
  corresponde.

El detalle está en [PROJECT_MAP.md](PROJECT_MAP.md). Los historiales por sprint
se preservan en `legacy/documentation/history/`; no sustituyen el mapa actual.

## Orden de la raíz (2026-11-19)

El código V1, respaldos, cachés, manuales, auditorías e historiales se
consolidaron en la única carpeta física `legacy/`. Su subárbol Python se
conserva porque las pruebas históricas y shadow importan el shim V1; API y
dashboard montan esa ruta en solo lectura. Compose usa checkpoints archivados
como semilla opcional al crear un volumen vacío. Datos, modelos, resultados,
experimentos vigentes, la bóveda Obsidian y Graphify permanecen en sus
ubicaciones.

## Alcance vigente

- Usuarios, proyectos, capas, datasets, modelos y trabajos en GeoCrop Studio.
- Solicitud de CSV a Earth Engine y exportación del composite anual a Drive,
  con salida automática o intento de un solo GeoTIFF COG.
- OAuth por usuario; cada persona selecciona su proyecto Cloud de GEE.
- La sección GEE incluye ayuda contextual sobre proyecto Cloud, audiencia OAuth,
  test users, URL de retorno y carga opcional de un cliente OAuth propio.
- Subida de CSV y GeoTIFF, mosaicos ZIP, entrenamiento y predicción raster.
- Importación de modelos `.pkl` de confianza, convertidos sin red a un ZIP
  portable antes de almacenarlos y utilizarlos.
- Cancelación cooperativa de predicciones y borrado de predicciones terminadas
  con sus resultados; las imágenes de entrada permanecen separadas.
- Evaluación espacial de predicciones binarias con polígonos independientes:
  etiqueta negativa concreta o agrupación explícita de todas las demás
  etiquetas no vacías. El historial de evaluaciones terminadas se puede borrar
  sin alterar predicciones ni capas.
- Herramientas del mapa para medir distancia geodésica aproximada y seleccionar
  entidades vectoriales mostrando sus atributos; el orden de capas admite
  arrastrar y soltar además de los controles con flechas. El nombre visible de
  una capa se puede editar desde su inspector sin renombrar el archivo fuente.
- Drive entrega TIFF(s), no un ZIP. El usuario descarga el resultado y, si son
  teselas, las comprime para cargarlas como mosaico; no existe importación
  automática desde Drive.
- Otras especies y detección forestal siguen fuera de los contratos
  operacionales. Studio incluye herramientas de investigación de Cannabis
  separadas del flujo de cerezo; no existe un detector satelital validado.

## Investigación experimental: Cannabis desde satélite

La ejecución del plan científico fue autorizada por el usuario y avanza en
paralelo al baseline de cerezo. El resultado actual es un piloto con cáñamo
(*Cannabis sativa*) como proxy agrícola, no un detector validado de Cannabis
medicinal ni un producto para Chile.

| Fase | Estado | Evidencia / brecha principal |
| --- | --- | --- |
| P0. Alcance | Parcial | Módulo separado y objetivo satelital definidos; faltan región final, unidad de decisión y tolerancia acordada a falsos positivos/negativos. |
| P1. Evidencia y factibilidad | Mayormente completada para el piloto Sentinel-2 | Bibliotecas, referencias negativas, fuente pública de cáñamo, receta y dataset auditados; sigue pendiente confirmar normalización de Colombia y completar SRF para todos los sensores. |
| P2. Protocolo y calidad | Parcial | Dataset v2 con 2.400 parcelas y cuatro tests protegidos; los grupos de bibliotecas foliares aún no tienen particiones asignadas y faltan etiquetas botánicas independientes. |
| P3. Viabilidad por sensor | Parcial | Sentinel-2 simulado/evaluado; faltan correspondencia SRF por escena, armonización de dominio y evaluación equivalente para WorldView-2/3 y FASat-Charlie. |
| P4. Evidencia foliar y bandas | Parcial | Comparación Matros–Montesinho y prueba de transferencia hoja→imagen; el clasificador satelital usa cáñamo administrativo, no separa Cannabis medicinal de todas las especies. |
| P5. Puente hoja–dosel–imagen | Parcial | Pilotos reales Sentinel-2 en Bélgica, Chequia y Eslovenia; faltan referencias de Cannabis medicinal con verdad de terreno y prueba en la región objetivo. |
| P6. Evaluación externa | Parcial; puerta no superada | Chequia AUC 0,725–0,734; Eslovenia 0,662–0,691 y FPR 13,6–15,2 % al umbral 0,5. Tests temporales, regionales e internacionales ya consumidos; no sirven para ajustar el siguiente modelo. Estonia tiene etiquetas, pero los controles disponibles quedaron demasiado distantes y se excluyó. |
| P7. Integración | No iniciada, deliberadamente | No integrar hasta disponer de validación prospectiva, criterios de aceptación y regresión compatible con cerezo. |

El [dataset v2](../experiments/spectral/audit-results/eurocrops_hemp_satellite_dataset_v2.csv)
tiene 2.400 filas: 295 de entrenamiento y 2.105 en cuatro tests reservados
(temporal, otra región belga y dos países). La prueba checa logra AUC 0,734
(Random Forest) y 0,725 (XGBoost); la eslovena baja a 0,691 y 0,662,
respectivamente. La transferencia entre países es parcial e inconsistente; no
acredita detección fiable de Cannabis medicinal. Ver
[informe del piloto](research/HEMP_SATELLITE_PILOT_2026-12-15.md).

**Siguiente etapa:** crear candidatos multirregionales y multitemporales con
parcelas de desarrollo nuevas, agrupar la evaluación por campaña/región y
reservar un test geográfico nuevo antes de entrenar. No reutilizar Bélgica
`be2`, Chequia, Eslovenia ni 2021 para ajustar. Para validar el objetivo
medicinal/chileno se necesitarán parcelas georreferenciadas con identidad
botánica confirmada.

## Conexión Google

El procedimiento está en
[GEE_GOOGLE_CLOUD_SETUP.md](guides/GEE_GOOGLE_CLOUD_SETUP.md). La URI local
predeterminada es http://localhost:3000/; producción debe configurar su URI
HTTPS real. El cliente OAuth Web no es una cuenta de servicio.

## Auditoría de seguridad y desarrollo

El estado del checkout y sus pendientes de operación están documentados en
[auditoría de seguridad](security/SECURITY_AUDIT_2026-11.md),
[auditoría de calidad/rendimiento](quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md)
y [runbook](operations/OPERATIONS_RUNBOOK.md). Compose falla cerrado si no se
definen `API_KEY` y `POSTGRES_PASSWORD`; el `.env` local ya fue configurado con
ambas variables sin exponer sus valores y conserva permisos `0600`. El 2026-11-20
se reconstruyeron y actualizaron API, dashboard, MLflow, model-importer y web;
sus healthchecks están saludables. No fue necesario editar `.env` en esa
actualización de dependencias. Los puertos host continúan enlazados a loopback.

La documentación se organiza conforme a un baseline de requisitos, arquitectura,
operación, calidad y seguridad, con la
[matriz de alineación](standards/ISO_ALIGNMENT_MATRIX.md). Es alineación de
ingeniería, no certificación ISO.

## Complemento P3: SRF WorldView/FASat — 2026-12-16

Se completó una simulación de firmas foliares Matros con 9 bandas WV-2 estimadas, 17 WV-3 de una planilla Apollo y 5 FASat/NAOMI SVO, manteniendo fuentes y grupos. El resultado es de compatibilidad de hoja a banda, no de clasificación satelital. La planilla WV-3 queda como fuente provisional: la copia primaria numérica no se obtuvo, no se verificó licencia abierta y se registraron los pequeños valores negativos recortados. P3 sigue parcial porque faltan SRF exactas por producto/escena e imágenes calibradas. Ver [informe y artefactos](research/SENSOR_SRF_COMPATIBILITY_2026-12-16.md). No hay imágenes originales del usuario en el repositorio.

## Herramienta experimental de escenas Cannabis — 2026-12-18

Implementado en área separada de Studio operacional: ficha de escena con
precarga opcional desde sidecars, asignación manual de sensor/unidad/roles de
banda, visor RGB e índices, polígonos etiquetables y exportación CSV resumida
por polígono. Las anotaciones quedan vinculadas al hash de la capa y no se
convierten en muestras de entrenamiento automáticamente. El contrato está en
[CANNABIS_RESEARCH_MODULE_V0.md](research/CANNABIS_RESEARCH_MODULE_V0.md).
La disponibilidad de esta herramienta no cambia el estado P7: faltan escenas
Cannabis con calibración interpretada y polígonos confirmados en terreno; no
hay detector satelital validado para plantaciones ilícitas ni integración al
baseline.

## Aclaración del objetivo de uso — 2026-12-20

El objetivo futuro aclarado por el usuario es ayudar a localizar **plantaciones
candidatas de Cannabis sativa** en imágenes satelitales, con una posible
aplicación de apoyo al trabajo cooperativo entre policías y el Centro Espacial
Nacional. La etiqueta espectral debe representar presencia botánica/cultivo;
la legalidad se determina con fuentes externas autorizadas y revisión humana,
no con reflectancia. Esta es una visión de uso propuesta: no hay aquí evidencia
de convenio, despliegue ni validación para uso policial. La evaluación y ruta
completas están en
[informe integral de detección](research/INFORME_INTEGRAL_DETECCION_PLANTACIONES_CANNABIS_2026-12-20.md)
y [versión Word](research/INFORME_INTEGRAL_DETECCION_PLANTACIONES_CANNABIS_2026-12-20.docx).

## Experimento TESSERA — cerezo

El 2026-12-21 se completó una comparación preliminar con TESSERA 1.1 dClimate
real usando la exportación espacial O’Higgins 2024. Sobre un píxel medoid en
cada una de 3.139 parcelas, AP fue 0,7768 para 60 variables Sentinel, 0,8826
para 128 dimensiones TESSERA y 0,8960 para la combinación. Las métricas se
reprodujeron exactamente; los intervalos bootstrap son condicionales a OOF y
la evaluación no separa bloques geográficos ni valida transferencia temporal.
El resultado distingue cerezo de otras especies frutales, no evalúa Cannabis
y no habilita inferencia raster operacional. Protocolo, artefactos y límites:
[resultado TESSERA O’Higgins 2024](research/RESULTADO_TESSERA_CEREZO_OHIGGINS_2024_2026-12-21.md).
