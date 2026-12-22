# Contratos de dominio del módulo espectral — borrador v0

**Estado:** propuesta de investigación, no contrato operacional ni API aprobada. Se prepara tras auditar los CSV para que ambos datasets puedan formar una biblioteca maestra trazable y mantenerse separados del pipeline de cerezo.

## Principios

1. Conservar cada archivo fuente inmutable y asociar cada lote con SHA-256, procedencia, licencia/atribución y versión de metadatos.
2. Unificar nombres y tipos de metadatos, no el muestreo espectral, los valores ni las escalas. Cada medición guarda el eje nativo en nm y su arreglo de valores alineado; no se presupone una grilla uniforme.
3. La fuente es procedencia, no una feature predictora. Los IDs se prefijan por biblioteca para evitar colisiones.
4. Diferenciar ID de medición, grupo de planta y grupo de evaluación. Las hojas repetidas de una planta nunca se reparten entre entrenamiento y evaluación si el objetivo es generalizar a plantas nuevas.
5. Separar mediciones observadas de productos derivados: banda simulada, transformación, split y modelo llevan hashes de sus entradas y recetas.
6. No tratar un valor numérico entre 0 y 1 como reflectancia sin evidencia de calibración. No imputar ni recortar sin una decisión versionada.

## Entidades candidatas

### `SourceLibraryManifest`

| Campo | Tipo/contenido | Obligación |
| --- | --- | --- |
| `schema_version` | versión semántica del contrato | requerido |
| `source_id` | ID estable y namespaced, p. ej. `colombia_cannabis_library_v1` | requerido |
| `source_uri` | ruta relativa o referencia citable | requerido |
| `sha256` | hash de los bytes fuente originales | requerido |
| `citation` / `license` / `attribution` | referencia bibliográfica y términos de uso comprobados | requerido antes de distribución |
| `row_count`, `metadata_fields` | resultado auditado de importación | requerido |
| `wavelength_range_nm`, `grid_description` | mínimo/máximo y descripción (uniforme/no uniforme) | requerido |
| `instrument`, `calibration`, `processing` | fuente explícita y nivel de evidencia | registrar `unknown` si falta |
| `audit_report_id` | enlace a informe/manifiesto de auditoría | requerido |

### `SpectralMeasurement`

Una fila original del CSV se transforma en una medición con valores intactos y procedencia de fila.

| Campo | Tipo/contenido | Obligación |
| --- | --- | --- |
| `measurement_id` | ID namespaced y estable, derivado de source + fila/hash | requerido |
| `source_id`, `source_row_number` | referencia exacta al origen | requerido |
| `taxon` | especie o estado de identificación; separado de cultivar | requerido para preguntas interespecie |
| `cultivar_or_genotype` | etiqueta original más etiqueta canónica opcional | nullable si no informado |
| `plant_group_id` | grupo biológico de independencia, namespaced | requerido para split agrupado |
| `collection_date`, `phenological_stage`, `leaf_position` | campos originales y versión de mapeo | nullable; no inferir etapa desde fecha |
| `treatment` | campos experimentales como `soil=Control/Fertilised` | nullable si no informado |
| `sex_or_state` | etiqueta original (`Female`, `Male`, `Dead`, etc.) | guardar sin reinterpretar |
| `instrument_id`, `calibration_status`, `value_scale_status` | categorías con evidencia y fuente | requerido, admite `unknown` |
| `wavelength_nm[]`, `value[]` | grilla nativa y vector de misma longitud | requerido; ambos estrictamente ordenados |
| `source_value_text` | opcional para auditar conversión decimal | preservar si se materializa valor transformado |

**Grupos derivados de la auditoría actual:** Colombia usa `variety + plant_id` para formar los 100 grupos; Matros usa `Genotype + Soil + Plant` para los 240 grupos. En Matros hay tres hojas técnicas por grupo. Estas reglas son específicas de esas fuentes, no defaults universales.

### `SensorResponseProfile`

| Campo | Tipo/contenido | Obligación |
| --- | --- | --- |
| `sensor_id`, `instrument_generation`, `band_id` | identidad versionada de sensor/banda/producto | requerido |
| `profile_source`, `profile_uri`, `retrieved_at`, `sha256` | procedencia/copia exacta de la SRF | requerido |
| `wavelength[]`, `wavelength_unit_original`, `wavelength_nm[]` | eje publicado y conversión canónica | requerido |
| `response[]`, `response_definition`, `normalization` | respuesta del sensor, unidades y normalización | requerido |
| `license_status`, `profile_quality_status` | estado de permisos y verificación | requerido |

Un perfil nominal con sólo centro/ancho o una imagen de gráfica no satisface este contrato como curva numérica. Se admite en inventario con `profile_quality_status=nominal_only` o `graph_only`, sin convolución.

### `BandHarmonizationRecipe`

| Campo | Tipo/contenido | Condición |
| --- | --- | --- |
| `input_library_hash`, `input_measurement_ids` | datos espectrales exactos | requerido |
| `sensor_profile_hash`, `band_ids` | SRF aprobada | requerido |
| `integration_method`, `wavelength_domain_nm` | método y soporte usado | requerido |
| `response_coverage_fraction` | masa de respuesta dentro del soporte medido | calcular por firma y banda |
| `coverage_threshold`, `truncated_response_policy` | umbral aprobado y conducta fuera del soporte | fijar antes de comparar |
| `radiometric_compatibility_status` | `compatible`, `conditional`, `incompatible`, `unknown` con evidencia | requerido |
| `output_scale`, `code_version`, `created_at` | unidad de salida y reproducibilidad | requerido |

No producir banda si la escala es incompatible/desconocida para la interpretación prevista, si falta respuesta en una parte fuera del soporte, o si la cobertura queda por debajo del umbral aprobado. No extrapolar ni renormalizar truncamientos en silencio.

### `ExperimentSpec` y `ModelManifest`

- `ExperimentSpec` debe congelar pregunta, unidad de predicción, etiquetas permitidas, fuentes incluidas, controles, agrupación train/validation/test, métricas primarias/secundarias, manejo de clases ausentes y condiciones de exclusión.
- `ModelManifest` debe registrar versión del módulo/contrato, hashes de datos y perfiles, manifiesto de grupos/splits, pasos de preprocesamiento con ajuste sólo en train/fold, hiperparámetros, umbral/calibración, semilla, dependencias y versión de código.
- Ninguna métrica se publica como generalización entre especies si no hay plantas negativas comparables. Resultados de clasificación de cultivar, sexo/estado o tratamiento se etiquetan con su pregunta real.

## Mapeo provisional de los archivos auditados

| Campo común | Colombia | Matros |
| --- | --- | --- |
| Identificador de fuente | `colombia_cannabis_library_v1` (provisional) | `matros_2023` |
| Especie | Cannabis sativa según README | Cannabis sativa según artículo |
| Cultivar/genotipo | `variety` | `Genotype` |
| Grupo de planta | `variety + plant_id` | `Genotype + Soil + Plant` |
| Fecha/etapa | `date`; etapa aún no reconciliada | etapa/campaña no está en el CSV revisado |
| Repetición/hoja | `leaf_location` y fecha | `Leaf` (tres por grupo) |
| Tratamiento | no observado | `Soil` |
| Sexo/estado | no observado | `Gender`; guardar `Dead` sin inferir sexo |
| Eje nativo | 2.442 valores, no uniforme, 410,029–889,856 nm | 2.151 valores, paso 1 nm, 350–2.500 nm |
| Escala declarada | normalización de fórmula desconocida; no asumir reflectancia | artículo reporta reflectancia calibrada con blanco y oscuro |

## Decisiones antes de congelar v1

1. Resolver licencia, procedencia y cuatro fechas de Colombia con su responsable.
2. Verificar versión y derechos de cada archivo SRF, y fijar regla cuantitativa de cobertura.
3. Determinar el objetivo P0: caracterización interna Cannabis, clasificación interespecie, sexo/cultivar, u objetivo espacial; no mezclar métricas entre preguntas.
4. Elegir granularidad de almacenamiento (JSON/Parquet/tablas relacionales) según uso; no mantener copias paralelas como autoridades distintas.
5. Decidir si las entidades se implementan como modelos del módulo Python o contratos de intercambio. Según ECC `contract-first`, no introducir OpenAPI/JSON Schema de servicio hasta que exista consumidor independiente o interfaz estable.

## Revisión

Esta v0 está lista para revisión de alcance y semántica; no se implementará ni integrará hasta que P1 cierre las incógnitas científicas y el usuario valide el objetivo del módulo.
