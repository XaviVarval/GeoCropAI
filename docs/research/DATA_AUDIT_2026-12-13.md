# Auditoría inicial de bibliotecas espectrales — 2026-12-13

## Alcance y método

Se inspeccionaron los dos CSV originales en modo lectura. El script usa la biblioteca estándar de Python, conserva la representación original de cada archivo, calcula SHA-256, cuenta filas/columnas, interpreta la convención decimal de cada fuente y revisa longitudes de onda, valores numéricos, metadatos, grupos y espectros duplicados. La salida reproducible está en [`experiments/spectral/audit-results/library_audit_2026-12-13.json`](../../experiments/spectral/audit-results/library_audit_2026-12-13.json); el código está en [`experiments/spectral/audit_libraries.py`](../../experiments/spectral/audit_libraries.py).

La auditoría estructural no valida la calibración original, la identidad botánica ni la correspondencia de una curva con un individuo. No se calculará una puntuación DQS genérica: ponderar oportunidad temporal y completitud como si fueran una tabla operacional ocultaría los riesgos científicos específicos.

## Resultados por fuente

| Fuente | Filas | Bandas | Cobertura medida | Grupos de planta | Valores válidos | Observaciones |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Colombia (`db_aver_norm.csv`) | 800 | 2.442 | 410,029–889,856 nm; paso mediano 0,197 nm, no uniforme | 100 (`variety`, `plant_id`) | 1.953.600; 0 faltantes o no finitos | 812 valores negativos; sin valores >1; 0 claves compuestas o espectros repetidos |
| Matros et al. (2023) | 720 | 2.151 | 350–2.500 nm; paso 1 nm | 240 (`Genotype`, `Soil`, `Plant`) | 1.548.720; 0 faltantes o no finitos | Ocho genotipos; 15 plantas por genotipo y condición de suelo; tres hojas por planta; 0 claves o espectros repetidos |

Los dos originales juntos tienen 1.520 mediciones de hoja de *Cannabis sativa*. No son 1.520 unidades independientes: Colombia repite mediciones por planta, fecha y posición foliar; Matros tiene tres hojas técnicas por planta. Las particiones de evaluación deben agrupar por unidad biológica y mantener cada cohorte de suelo diferenciada.

## Hallazgos y límites de uso

### Colombia

- El archivo mide 23.239.025 bytes y su SHA-256 es `ae787fc9db3e8b7dd586e5a33fb947e9844267c14913ebdbff9d3ec836584ef7`.
- Usa `;` como separador y coma decimal. Tiene cuatro campos de metadatos y 2.442 bandas. La grilla es estrictamente creciente, pero no uniforme; no se debe inferir la longitud de onda desde un índice de columna ni tratarla como paso constante.
- Aparecen cuatro fechas, 100 combinaciones variedad-planta, cuatro variedades y 400 hojas inferiores más 400 superiores. Cada grupo tiene ocho firmas.
- El README local describe captura con Ocean Optics RED TIDE USB650, referencia blanca y tres etapas fenológicas, y declara licencia CC BY 4.0. La fórmula de la normalización no está descrita. El CSV contiene cuatro fechas, frente a las tres etapas del README; además el README habla de archivos `.txt` aunque el recurso entregado es CSV. Se requiere aclarar la asignación fecha-etapa y la licencia/procedencia con el responsable antes de redistribuir o interpretar la escala como reflectancia.
- Hay 812/1.953.600 valores espectrales bajo cero (0,0416%), con mínimo `-0,089460693`. No se recortan ni imputan: pueden reflejar corrección instrumental/procesamiento y se necesita explicación del productor, en especial para las bandas afectadas.

### Matros et al. (2023)

- El archivo mide 18.453.406 bytes y su SHA-256 es `f7c19c222561226442b0f9ffaecdac8a83bc3bf849349dd73dbf68b62e04e708`.
- Usa `;`, punto decimal y cinco campos de metadatos. El suplemento del artículo identifica ocho cultivares, dos condiciones de suelo y tres hojas por planta. La etiqueta `Plant` se reinicia entre condiciones; agrupar sólo por genotipo y nombre de planta fusionaría plantas distintas. El grupo de partición propuesto incluye genotipo, suelo y planta.
- Las etiquetas de género/estado son 420 `Female`, 285 `Male` y 15 `Dead`. Las 15 mediciones `Dead` se conservan como estado distinto y se excluyen de cualquier pregunta de sexo salvo definición documentada por los autores.
- El artículo indica que las firmas son reflectancia calibrada entre 0 y 1 usando blanco y corriente oscura. La auditoría del CSV encontró rango `0,031467635`–`0,665734708`. No equiparar esto automáticamente con la escala de Colombia: son campañas, equipos y tratamientos distintos.
- El CSV se proporciona como material suplementario de un artículo de acceso abierto con licencia CC BY. Registrar la cita del artículo y la atribución exigida por esa licencia al redistribuir.

## Consecuencias para la biblioteca maestra

1. Se confirma la decisión de formar un catálogo lógico conjunto con procedencia y metadatos originales. No apilar directamente las dos matrices anchas: difieren en grilla, convención decimal, metadatos, equipo, tratamiento y estado radiométrico.
2. Guardar intactos los CSV de origen y registrar hashes. Normalizar sólo la forma del esquema; mantener valores y ejes nativos.
3. Colombia sólo cubre 410,029–889,856 nm; Matros cubre 350–2.500 nm. El intervalo de soporte compartido medido es 410,029–889,856 nm. Cualquier convolución con una SRF fuera del soporte válido de la firma requiere cobertura explícita y regla de aceptación, no extrapolación silenciosa.
4. Los 812 valores negativos de Colombia bloquean suponer reflectancia física no negativa o corregir a cero. La armonización se diseña después de obtener la receta exacta de OceanView/R y validar la exportación.
5. Ambas fuentes contienen sólo *Cannabis*. Permiten caracterizar variación de cultivar, sexo/estado y tratamientos dentro de Cannabis, pero no entrenar ni evaluar discriminación entre Cannabis y otras especies. Hace falta una colección negativa comparable, etiquetada y con grupos independientes.
6. La fuente Colombia aporta repetición temporal por planta; Matros aporta tres hojas por planta en una combinación cultivar-suelo. El split aleatorio por fila del baseline no sirve para estos experimentos: la partición deberá agrupar planta y, según la pregunta, reservar además campaña/sitio/fecha.

## Referencias

- README entregado junto a la biblioteca Colombia: `Biblioteca Espectral/readme db-_aver_nom.txt`.
- Matros, A. et al. (2023). [Non-invasive assessment of cultivar and sex of *Cannabis sativa* L. by means of hyperspectral measurement](https://doi.org/10.1002/pei3.10116). *Plant-Environment Interactions*, 4, 258–274. El artículo describe calibración reflectante y disponibilidad del CSV suplementario.
- Licencia declarada localmente para Colombia: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

## Pendientes P1

- Solicitar al responsable de Colombia la receta de normalización, identificación de las cuatro fechas, trazabilidad por planta y confirmación de atribución/licencia.
- Verificar en el suplemento/artículo completo la instrumentación, geometría, fecha y pasos de calibración asociados exactamente a este CSV.
- Continuar la verificación integral y versionado de las curvas numéricas según [`SENSOR_SRF_INVENTORY_2026-12-13.md`](SENSOR_SRF_INVENTORY_2026-12-13.md); bandas nominales no reemplazan curvas de respuesta.
- Localizar bibliotecas negativas con mismo dominio de medición y confirmar permisos de datos e imágenes.
- Cerrar D1–D5 del plan antes de entrenar o seleccionar una unidad operacional.
