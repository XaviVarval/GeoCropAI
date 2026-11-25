# Revisión de rendimiento — 2026-11-25

## Actualización: capa multiclase grande

- El proyecto 17 contiene una capa de predicción con 334.803 polígonos y
  165.332.652 bytes. Comprimir una lectura local con gzip nivel 1 produjo
  18.190.461 bytes en 0,91 s; esta medición no incluye red, descompresión ni
  dibujo Leaflet. Nginx habilita gzip para `application/geo+json`.
- Al completar una nueva predicción, las capas vectoriales de predicción de
  al menos 50.000 geometrías o 25 MiB quedan disponibles en el panel Capas
  sin activarse automáticamente. Se muestra el raster del resultado y se avisa
  de la capa grande; el usuario puede activarla expresamente. Las preferencias
  de visibilidad existentes se respetan.
- La capa vectorial de referencia para evaluación solo se solicita al abrir
  esa sección. El CSV, los rasteres y las geometrías originales no cambian.
- Se probó un índice espacial GeoPackage de la capa grande: su construcción
  tomó 10,31 s y una consulta local pequeña devolvió 3,31 MiB en 0,37 s.
  Una consulta de toda la extensión devolvió 180,69 MiB en 15,38 s. Se requiere
  integrar límites, generación concurrente y filtros de atributos antes de
  ofrecer consultas espaciales en producción; este experimento no modifica
  los archivos del proyecto.

## Evidencia del entorno actual

- Proyecto 17: 9 capas vectoriales visibles, 56,1 MiB de GeoJSON en disco; la mayor ocupa 32,4 MiB. La interfaz solicita todas las capas visibles al abrir el proyecto.
- Proyecto 17: 17 rasteres, 3053 MiB en total; el mayor ocupa 1574,2 MiB. Su tamaño explica que una predicción completa necesite medir lectura, inferencia, vectorización y publicación por separado.
- En reposo, `docker stats --no-stream` mostró aproximadamente 203 MiB para la API y 33 MiB para el worker TESSERA, con menos de 0,2 % de CPU cada uno. Esta muestra no caracteriza su comportamiento bajo carga.
- El build web produjo 145,93 KiB de JavaScript y 19,48 KiB de CSS comprimidos. El tamaño inicial no es la principal señal de este caso; la cantidad de geometrías cargadas sí merece atención.
- No había jobs activos al revisar la base. No se ejecutaron entrenamientos ni predicciones para no confundir un benchmark con las operaciones del usuario.

## Cambios aplicados al visor

1. Se estabilizó el callback de selección de entidades. Antes cambiaba de identidad en cada render de `Workspace`, por lo que invalidaba `memo(MapLayerRenderer)` en todas las capas visibles. Ahora la identidad permanece estable durante actualizaciones no relacionadas.
2. Las solicitudes simultáneas del mismo GeoJSON comparten una promesa. Al abrir el proyecto, el cargador inicial y la selección automática de la capa de referencia podían solicitar la misma capa antes de que terminara la primera descarga.
3. Al cambiar de proyecto se vacían los GeoJSON, filtros y previews anteriores; se revocan las URLs de blobs. Las respuestas de cargas anteriores no se incorporan al nuevo proyecto.

Estas mejoras eliminan trabajo duplicado y retención de datos entre proyectos. No se atribuye un porcentaje de aceleración porque Chrome no está instalado en este entorno y no se pudo capturar una traza de interacción.

## Próximas mejoras, ordenadas por impacto probable

| Prioridad | Área | Intervención | Medición y condición de aceptación |
| --- | --- | --- | --- |
| 1 | Capas vectoriales | Preparar un formato espacial por teselas o por extensión visible para capas grandes, manteniendo una descarga completa separada. Evitar parsear y montar los 56 MiB del proyecto al inicio. | Comparar bytes transferidos, tiempo a primera capa y latencia al mover/filtrar con 9 capas visibles. Verificar igualdad de atributos y geometrías al descargar. |
| 2 | Predicción | Medir por etapa lectura, inferencia, vectorización, previews y registro. Si la vectorización domina, permitir obtener primero el raster de clases/probabilidad y generar polígonos de forma diferida y cancelable. | Reducir tiempo hasta el primer resultado sin alterar los píxeles ni perder la opción de polígonos. Validar equivalencia espacial. |
| 3 | TESSERA | Sustituir el índice de coordenadas y solapamientos en RAM por SQLite temporal o clasificación externa con las mismas reglas de redondeo y deduplicación. | Medir RSS y tiempo con el dataset de referencia; comparar conteos y CSV final por checksum lógico. |
| 4 | Jobs | Ejecutar entrenamientos y predicciones en workers durables, independientes del proceso HTTP, con cuotas de CPU/RAM y recuperación tras reinicio. | Cancelación efectiva, ausencia de jobs eternamente `running` y mismo resultado científico. |

La auditoría previa está en `docs/quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md`. Sus observaciones sobre el tramo final de la predicción y el coste de GeoJSON siguen vigentes.
