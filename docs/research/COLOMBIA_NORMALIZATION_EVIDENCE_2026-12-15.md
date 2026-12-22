# Escala de la biblioteca Colombia: evidencia y decisión

El [artículo original](https://pmc.ncbi.nlm.nih.gov/articles/PMC12595002/pdf/) describe calibración previa con referencia blanca de 99 % y objeto oscuro. Luego recorta extremos ruidosos y aplica **linear scaling normalization** a las curvas. No aporta una ecuación ni parámetros por firma para deshacer ese escalado. Aclara que hubo cuatro fechas de medición: dos de vegetativo temprano, una de floración temprana y una de floración media. Esto resuelve la aparente contradicción de cuatro fechas frente a tres etapas.

Auditoría directa del CSV original `db_aver_norm.csv` (SHA-256 `ae787fc9db3e8b7dd586e5a33fb947e9844267c14913ebdbff9d3ec836584ef7`): las **800 filas tienen máximo exactamente 1**, ninguna tiene mínimo exactamente 0, **133 filas tienen al menos un valor negativo** y hay 812 celdas negativas en total. Los mínimos por fila van de −0,089460693 a 0,2087034. Este patrón es compatible con un escalado por máximo o pico de cada firma; **no demuestra cuál fue la fórmula exacta**. En particular, no respalda min–max por fila a [0,1].

**Decisión experimental:** tratar Colombia como señal espectral relativa normalizada. Puede aportar información sobre forma y posición de rasgos, con comparación entre plantas condicionada por el escalado. No etiquetar sus valores como reflectancia absoluta ni usarlos para simulación radiométrica directa de bandas o comparación de magnitudes con Matros/Sentinel-2. La inversión del escalado requiere datos crudos o receta y parámetros del productor.

La biblioteca Matros, descrita por separado como reflectancia calibrada, queda como fuente inicial para simulación de bandas foliares. Incluso allí, la simulación no valida por sí sola transferencia de hoja a píxel satelital.
