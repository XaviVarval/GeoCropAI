# Informe integral: ruta para detectar plantaciones sospechosas de Cannabis desde satélite

**Fecha de corte:** 21 de diciembre de 2026  
**Propósito:** explicar el objetivo, la evidencia disponible, las limitaciones y el trabajo que falta para construir un sistema futuro de apoyo a la localización de plantaciones de Cannabis sativa.  
**Uso futuro propuesto por el usuario:** apoyo a trabajo cooperativo entre policías y el Centro Espacial Nacional (CEN). No existe aquí evidencia de un acuerdo institucional, despliegue ni autorización operativa.

## 1. Resumen ejecutivo

La biblioteca foliar de Cannabis sí sirve para preguntar si la forma espectral observada en hojas podría conservar señales útiles cuando se traduce a las bandas de Sentinel-2, WorldView-2, WorldView-3 o FASat-Charlie. Ya hicimos esa traducción para varias respuestas espectrales y una primera comparación con hojas de otras especies. El resultado indica que hay especies vegetales que se parecen a Cannabis en bandas satelitales anchas. Eso es un hallazgo útil para diseñar los controles y evita asumir que una firma foliar será única.

También existe un piloto con imágenes Sentinel-2 y parcelas europeas etiquetadas administrativamente como cáñamo. Random Forest y XGBoost obtuvieron señal parcial en algunas pruebas, pero el rendimiento varió mucho por año y país. Es evidencia de factibilidad para una pregunta más estrecha —cáñamo frente a cuatro cultivos comparadores en ciertos conjuntos de Europa—, no una validación de plantaciones ilegales, Cannabis de Chile ni una herramienta policial.

La diferencia central es esta: **las firmas de hojas pueden ayudar a priorizar qué señales buscar; la detección en una imagen real debe aprenderse y evaluarse con parcelas de Cannabis confirmadas y controles de la misma clase de imagen y contexto.** La legalidad no es una propiedad espectral. El modelo podría señalar una zona como candidata a cultivo de Cannabis; la calificación de ilegal y cualquier actuación deben depender de fuentes externas autorizadas y revisión humana.

El primer demostrador razonable puede ser de un solo sensor y una sola región, probablemente WorldView-3 si llega una escena adecuada con metadatos y parcelas verificadas. Un primer objetivo práctico de trabajo es reunir al menos diez parcelas independientes por clase; es una meta para probar el flujo, **no** un tamaño estadístico suficiente para uso operativo. Los píxeles que se extraen dentro de una parcela no cuentan como parcelas independientes. Para sostener uso institucional harán falta más lugares, fechas, condiciones, sensores, controles y una prueba externa nueva, con tamaño definido por los errores que las instituciones acepten.

Para comunicar el trabajo de forma práctica, el informe agrupa la investigación en **tres pruebas progresivas**: compatibilidad de firmas con sensores, separabilidad en imágenes reales y entrenamiento/evaluación de un modelo preliminar. El plan científico contiene experimentos más específicos (A–H); agruparlos aquí no significa que las tres pruebas estén completadas. La primera tiene resultados exploratorios parciales; las dos restantes siguen pendientes para plantaciones objetivo verificadas.

## 2. Qué queremos construir

### 2.1 Objetivo científico

Evaluar en qué condiciones se pueden identificar en imágenes satelitales zonas cultivadas con Cannabis sativa frente a otras coberturas plausibles, con errores medidos y límites explícitos. El resultado del modelo debe ser una **lista o mapa de zonas candidatas**, con sensor, fecha, producto, evidencia y nivel de incertidumbre, para que una persona analista las revise.

La unidad de decisión todavía debe fijarse en la fase de alcance: píxel, grupo de píxeles, polígono candidato o parcela. Para una plantación, normalmente interesa una unidad espacial que corresponda al lote o parche, no una etiqueta independiente por cada píxel.

### 2.2 Objetivo de uso futuro

La visión comunicada por el usuario es que, a futuro, el sistema pueda apoyar trabajo cooperativo de policías y el Centro Espacial Nacional. El camino técnico debe demostrar primero que localiza cultivos candidatos y cuántas falsas alarmas produce. Si algún resultado se usa en un proceso institucional, se necesitan además protocolos de revisión, trazabilidad de escenas y modelos, acceso controlado a ubicaciones sensibles, registro de decisiones humanas y revisión jurídica y de gobernanza por las instituciones responsables.

El modelo no debe emitir una conclusión de ilegalidad, atribuir una plantación a una persona ni servir por sí solo como fundamento de una actuación. Una imagen no informa necesariamente permisos, propiedad, autorizaciones, identidad del responsable ni circunstancias legales.

### 2.3 Qué significa “ilegal” para este problema

Es útil separar tres etiquetas que a veces se mezclan:

1. **Presencia botánica:** Cannabis sativa confirmada, otra especie o especie desconocida.
2. **Uso/forma de cultivo:** cáñamo industrial, cultivo medicinal, cultivo al aire libre, invernadero u otra categoría, si la evidencia la aporta una fuente fiable.
3. **Condición legal:** autorizada, no autorizada o desconocida, determinada mediante registros o investigación institucional autorizada, no por el espectro.

La señal satelital puede contribuir sobre todo a la primera categoría y, en algunos casos, a patrones de cultivo. La condición legal debe guardarse en una fuente y proceso separados. El conjunto de entrenamiento espectral puede tener una clase botánica positiva “Cannabis confirmado”; un atributo legal separado no debe entrar como si fuera una banda del sensor.

## 3. Cómo se conectan las firmas de hojas con las imágenes

Una firma de laboratorio contiene muchas mediciones estrechas a través de la longitud de onda. Un sensor satelital mide sólo bandas concretas, y cada banda integra una franja espectral con una respuesta propia. La **respuesta espectral del sensor** (SRF) funciona como una ponderación: se integra la firma foliar contra esa curva y se obtiene una estimación de lo que habría medido esa banda si la hoja estuviera observada por ese sensor.

Ese cálculo responde: **“¿qué valores de banda podrían representar estas hojas bajo este sensor?”** No responde todavía: **“¿qué píxel de una imagen real es Cannabis?”** Un píxel real contiene una combinación de hojas, suelo, sombra, humedad, otras plantas, atmósfera y geometría de observación. La fenología, edad, manejo y estrés también cambian la señal. La hoja y el píxel son unidades físicas distintas.

En forma resumida:

```mermaid
flowchart LR
  A[Firmas foliares Cannabis] --> B[Auditar escala y grupos]
  C[Respuestas SRF por sensor] --> D[Bandas sintéticas comparables]
  B --> D
  D --> E[Hipótesis de bandas y especies parecidas]
  F[Imágenes satelitales calibradas] --> G[Muestras por píxel o parcela]
  H[Parcelas Cannabis confirmadas] --> G
  I[Controles locales comparables] --> G
  E --> J[Experimento por sensor]
  G --> J
  J --> K[RF/XGBoost y baselines]
  K --> L[Test externo por sitio/fecha]
  L --> M[Candidatos para revisión humana]
```

Las firmas foliares y las bandas sintéticas aportan una referencia científica; **las muestras de imagen con etiquetas confiables forman el conjunto decisivo para el modelo satelital**.

### 3.1 Cómo se usan juntas las bibliotecas y las parcelas reales

Hay dos clases de observaciones y no se deben confundir:

- **Referencia foliar:** cada registro de Colombia o Matros describe una hoja medida en laboratorio. Se conserva con su unidad, escala, planta y procedencia. Al integrarlo con la SRF de un sensor se obtiene una hipótesis de valores por banda para esa hoja; no una etiqueta de píxel satelital.
- **Dataset satelital:** cada observación procede de un píxel o de un resumen de parcela dentro de una escena real. Sus variables son las bandas y, si corresponde, índices calculados para ese sensor, producto, fecha y unidad. La etiqueta positiva se asigna por evidencia botánica independiente de Cannabis; los controles deben representar otras especies y coberturas plausibles.

Por tanto, **no se apilan las filas foliares y las filas de píxel en una tabla como si fueran la misma medición**. Las bibliotecas ayudan a formular qué señal esperar, elegir bandas que merece la pena estudiar y anticipar especies confundibles. Las parcelas reales aportan el dominio que el modelo debe aprender. Si hay varias parcelas confirmadas, sí se construye un dataset de imagen nuevo: positivos de Cannabis más controles locales, extraídos de escenas con metadatos y calidad conocidos. Muchas muestras de píxel de una sola parcela no equivalen a muchas parcelas independientes; la separación entre entrenamiento y evaluación debe hacerse por parcela/sitio y, cuando sea posible, por fecha.

La integración se prueba en dos pasos. Primero se compara la plantilla foliar transformada por la SRF con la distribución de bandas observada dentro de las parcelas. Una comparación física de magnitudes exige radiometría y unidades compatibles; si la escena conserva DN, la semejanza de forma puede explorarse con cautela, pero no presentarse como reflectancia comparable. Después se entrena un baseline con bandas/índices de las imágenes reales y se contrasta con otro que añada, de forma opcional, una característica de similitud con la biblioteca (por ejemplo, ángulo espectral). Ambos se evalúan en parcelas o sitios reservados. Así se mide si las firmas mejoran el modelo en datos que no participaron en el ajuste.

Si solo hay parcelas positivas, se puede estimar variación entre parcelas y comprobar si se parecen a la plantilla foliar; no se puede medir bien cuántas otras coberturas producirían falsas alarmas ni demostrar separación binaria. Hacen falta negativos comparables. Si las variables derivadas de las bibliotecas no mejoran la evaluación independiente, no es necesario usarlas en el modelo final: el trabajo previo igualmente habrá servido para plantear y evaluar hipótesis, orientar los controles y documentar los límites espectrales.

## 4. Qué datos tenemos

### 4.1 Bibliotecas de Cannabis

| Fuente | Tamaño y cobertura auditados | Qué aporta | Límite principal |
| --- | --- | --- | --- |
| **Colombia** (`db_aver_norm.csv`) | 800 firmas; 100 grupos de planta; 2.442 columnas espectrales entre 410,029 y 889,856 nm; cuatro variedades y campos de fecha/hoja | Diversidad de Cannabis medicinal y observaciones en etapas/posiciones de hoja; permite estudiar forma de la señal visible–NIR | Los valores están normalizados. El artículo describe escalado lineal, pero no da la fórmula ni sus parámetros para recuperar reflectancia absoluta. 133 firmas contienen valores negativos. No se puede comparar magnitud física con otra fuente ni simular reflectancia absoluta de forma defendible. |
| **Matros et al. (2023)** | 720 firmas; 2.151 longitudes entre 350 y 2.500 nm; 240 grupos `Genotype + Soil + Plant`, tres mediciones por grupo | Es la fuente actual más útil para integración con SRF, porque el informe de auditoría la trata como reflectancia calibrada y cubre VNIR y SWIR | Son mediciones foliares en condiciones de estudio, no píxeles satelitales ni una muestra representativa de cultivos ilícitos chilenos. Sólo contiene la clase Cannabis, sin especies negativas dentro de la misma campaña. |

Las dos bibliotecas **se armonizan primero como catálogo**, conservando fuente, unidad, escala, planta, variedad, fenología, fecha, hoja y procesamiento. No se concatenan los valores como si fuesen mediciones equivalentes. El tramo compartido, aproximadamente 410–890 nm, permite explorar forma espectral común; Matros ofrece además SWIR, mientras Colombia no llega allí. El escalado de Colombia no se debe invertir mediante una fórmula inventada.

### 4.2 Otras especies y controles

- **Montesinho, Portugal:** 538 firmas de hojas correspondientes a 313 hojas y 15 especies. Se usaron como comparadores foliares contra Matros en la simulación Sentinel-2. Es un conjunto de hojas, otro ecosistema y otra fuente; no sustituye controles de Chile ni controles de imagen.
- **Dataset GEE O’Higgins adjunto:** 53.363 filas, 60 variables predictoras y tres columnas de clase/identificación; 3.139 parcelas con 17 puntos cada una. Contiene cerezo como clase 1 y otras 19 especies como clase 0; **no contiene Cannabis**. Incluye bandas Sentinel-2 multitemporales, índices y Sentinel-1. Sirve para caracterizar cultivos y candidatos a negativos en el dominio satelital regional, siempre que sus etiquetas se revisen. No se debe mezclar directamente con firmas foliares o DN de WorldView.
- **EuroCropsV2:** parcelas administrativas europeas de cáñamo y cuatro cultivos comparadores (maíz, trigo, cebada y papa) permitieron un piloto Sentinel-2 de 2.400 parcelas. El cáñamo es Cannabis sativa, pero esos códigos no representan una verificación botánica independiente ni una etiqueta de cultivo ilícito. Es un proxy agrícola útil para un experimento acotado, no el conjunto objetivo final.
- **Dryad, Andes centrales:** se pudo ver un encabezado con nombres de especies y longitudes de onda aproximadamente 402–2.200 nm, pero no se obtuvo el archivo con sus filas y valores. Hoy no aporta resultados cuantitativos. Si se consigue el CSV completo y su documentación, podría aportar controles vegetales regionales; habría que revisar etiquetas, escala, licencia y calidad.

El CSV GEE tiene una puntuación estructural provisional de calidad de 88,6/100: no tiene faltantes y es consistente en su unidad de parcela, pero hay 4.893 filas repetidas y faltan coordenadas por píxel y procedencia detallada por escena. Esa puntuación evalúa estructura, no aptitud para detectar Cannabis.

### 4.3 Imágenes y metadatos aportados

- **WorldView-3:** hay un producto de ocho bandas VNIR Multi-8 con `.IMD` coincidente, nivel LV2A y pan-sharpening UNB. Se corrigió el mapeo visual a R=5, G=3, B=2, NIR1=7; SWIR no está en este TIFF. La imagen sirve para trabajar el flujo y, si se anotan referencias fiables, explorar muestras. Sus valores siguen siendo DN y el pan-sharpening impide asumir comparabilidad radiométrica sencilla. No se ha documentado como escena de una plantación ilícita confirmada.
- **Paquete WV-3 completo recibido después:** el producto `200015043812_01_P001_PSH` incluye TIFF de 9.266 × 8.408 píxeles, `.IMD`, `.XML`, `.RPB`, `.TIL`, `README`, licencia y `BROWSE`; el directorio `GIS_FILES` contiene shapefiles auxiliares de huella. El `.RPB` declara el modelo RPC00B y el `.TIL` identifica una tesela que apunta al TIFF; XML e IMD describen el producto y sus bandas. Es WV03 Multi-8 LV2A de 16 bits con pan-sharpening UNB y `radiometricLevel=Corrected`. **Multi-8 corresponde a las ocho bandas VNIR; este TIFF no contiene las ocho bandas SWIR de WV-3**, que pertenecen a otro producto. El IMD aporta `absCalFactor` y `effectiveBandwidth` por banda; eso es información útil para auditar la conversión, pero `Corrected` no equivale por sí solo a reflectancia de superficie. La carpeta revisada contiene el producto PSH; conviene buscar también el producto multiespectral original (`MUL`, si se entregó) antes de usar píxeles para estimar firmas.
- **FASat-Charlie:** el paquete de referencia incluye `IMAGERY.TIF`, `METADATA.DIM`, `RPC_B3.XML` y otros archivos. La auditoría determinó que es un producto 1A de cuatro bandas, de referencia de formato y no de una plantación Cannabis. El TIFF por sí solo no trae una geotransformación utilizable; deben conservarse DIM y RPC. El orden de bandas y la conversión radiométrica exactos se deben cotejar con documentación del producto antes de extraer una firma.
- **WorldView-2:** hay perfiles de respuesta espectral estimados y simulaciones exploratorias, pero no se ha auditado una escena real de cultivo ni un producto radiométrico de usuario.
- **Sentinel-2:** existe el CSV GEE y el piloto EuroCrops. El CSV O’Higgins guarda composiciones/ventanas, no el identificador completo de cada escena y plataforma por punto.

Los archivos de ejemplo no equivalen a verdad de terreno. En los artefactos científicos auditados todavía no hay un conjunto de positivos de una plantación objetivo, georreferenciados, confirmados y emparejados con imagen calibrada.

Hay una cautela concreta con una exportación anterior del módulo: contiene `class_label=cannabis` y `verification_status=field_confirmed`, pero `species_name=Sin confirmar` y no se ha reconciliado de forma independiente esa etiqueta con la escena y la evidencia de terreno. Por eso no la cuento como positivo verificado en este informe. Si corresponde al TIFF FASat que el usuario identificó como ejemplo sin plantación, la etiqueta debe revisarse antes de usar esa exportación como dato positivo. La fila tampoco era una tabla por píxel: el archivo auditado era resumen por polígono.

### 4.4 Módulo de investigación implementado

Se creó un módulo aislado del flujo operacional de cerezo. Permite seleccionar un ráster, asociar metadatos, asignar o revisar bandas, elegir composiciones e índices, dibujar polígonos con clase y estado de verificación, y exportar CSV de resumen o CSV por píxel. Las anotaciones se vinculan al hash de la capa.

El CSV por píxel conserva sensor/producto/unidad declarados, geometría, coordenadas de píxel, valores almacenados y metadatos de la muestra. El límite por polígono es configurable; el valor inicial es 100 píxeles y el máximo documentado es 10.000. La extracción no convierte automáticamente los valores almacenados a reflectancia. La exportación anterior que dio cero píxeles se corrigió; se generó una copia que sí recuperó píxeles, pero esa copia era un resumen de polígono, no una tabla de 100 píxeles. No se deben reutilizar esas filas como si fueran muestras de entrenamiento.

La aplicación y sus polígonos son herramientas de captura de evidencia. Una geometría etiquetada no es automáticamente verdad de terreno; hay que saber cómo se confirmó y cuándo.

## 5. Qué aprendimos sobre proximidad espectral

### 5.1 Simulación de Matros a bandas de sensores

El código integra las 720 firmas de Matros con las curvas recopiladas para:

- 7 bandas Sentinel-2 usadas en el análisis foliar;
- 9 respuestas estimadas de WorldView-2;
- 17 respuestas de WorldView-3 obtenidas de una planilla de terceros y aún provisionales;
- 5 respuestas de FASat/NAOMI obtenidas de SVO.

La matriz WV-3 contiene 720 filas y 31 variables sintéticas para WV-2, WV-3 y FASat; conserva los 240 grupos biológicos. Es una matriz de **hojas simuladas**, no una matriz de píxeles satelitales. La SRF de WV-2 es estimada, la de WV-3 no es la tabla primaria del fabricante y las curvas FASat sirven para simular bandas, no para calibrar el TIFF.

### 5.2 Comparación foliar con 15 especies

En bandas Sentinel-2 simuladas, las medianas de Cannabis quedaron espectralmente próximas a algunas especies de Montesinho. En S2A, los ángulos espectrales de medianas más bajos fueron:

| Comparador | Ángulo de mediana frente a Cannabis | Interpretación |
| --- | ---: | --- |
| *Trifolium repens* | 4,21° | Comparador más próximo en el análisis principal; primero en 91,2 % de 500 remuestreos por planta/hoja. |
| *Crataegus monogyna* | 4,89° | También cercano en las bandas agregadas. |
| *Fraxinus angustifolia* | 5,20° | Tercero en S2A/S2B; el orden cambia algo con S2C. |
| *Erica arborea* | 5,36° | Se acerca al tercer lugar con S2C. |

Un ángulo pequeño describe similitud de forma entre vectores de banda; **no es una probabilidad ni una tasa de error**. El orden cambia si se usan sólo bandas VNIR, sólo SWIR o se quita una banda. Esto justifica conservar la identidad de cada especie negativa y medir falsas alarmas por especie. La comparación entre dos estudios todavía mezcla instrumento, ambiente, especie, campaña y condiciones de medición.

### 5.3 Transferencia directa de hoja a parcelas satelitales

Se usó como plantilla la mediana de Cannabis Matros simulada a Sentinel-2 y se ordenaron parcelas EuroCrops por ángulo. La AUC fue 0,650 en 2021, 0,751 en 2022 y 0,558 en 2023; la precisión promedio fue 0,405, 0,525 y 0,337. El comportamiento cambia por año. Esto muestra con números por qué una biblioteca foliar puede orientar el análisis, pero no sustituye muestras del dosel y de la imagen.

Este es un ejemplo ya ejecutado del puente hoja→bandas del sensor→parcelas satelitales: la plantilla provino de hojas Matros y las observaciones de prueba, de parcelas europeas de cáñamo Sentinel-2. No es un conjunto de imágenes de plantaciones chilenas confirmadas ni una prueba de ilegalidad. Sirve para medir si una plantilla foliar ordena algo de la señal satelital y también muestra que el efecto no se mantiene igual entre años. La futura comparación con parcelas reales de Cannabis debe incorporar controles locales y dejar sitios/fechas independientes para evaluar.

## 6. Qué aprendimos del piloto satelital de cáñamo

El piloto usó Sentinel-2 `SR_HARMONIZED`, siete bandas de reflectancia, una mediana estacional y medias por parcela. Los positivos son parcelas EuroCrops etiquetadas como cáñamo; los controles son cuatro cultivos agrícolas elegidos cerca. Los modelos RF y XGBoost no usaron código de cultivo, área o coordenadas como predictores. El umbral mostrado en los conteos fue 0,5.

| Evaluación ya realizada | RF: AUC; detectadas; falsas alarmas | XGBoost: AUC; detectadas; falsas alarmas | Qué demuestra y qué no |
| --- | --- | --- | --- |
| Entrenar 2022+2023, probar 2021 en Bélgica | 0,816; 10/35; 0/140 | 0,796; 9/35; 2/140 | Señal temporal parcial; la sensibilidad fue sólo 29 % y 26 % al umbral 0,5. |
| Entrenar Bélgica be3, probar be2 2023 | 0,840; 68/145; 13/580 | 0,817; 64/145; 21/580 | Transferencia regional dentro de Bélgica; sólo detectó 47 % y 44 % de positivos al umbral fijo. |
| Entrenar Bélgica, probar Chequia 2023 | 0,734; 17/32; 12/128 | 0,725; 18/32; 10/128 | Señal parcial entre países y muestra pequeña de 32 positivos. |
| Entrenar Bélgica, probar Eslovenia 2023 | 0,691; 83/209; 114/836 | 0,662; 75/209; 127/836 | Transferencia débil; falsas alarmas de 13,6 % y 15,2 % en esos controles. |

Además, la prueba 2023→2022 obtuvo AUC 0,603 para RF y 0,560 para XGBoost, mostrando que el cambio anual puede ser fuerte. La selección de controles está balanceada artificialmente; su precisión promedio no representa el valor predictivo en una búsqueda real donde las plantaciones sean raras.

El resultado útil es que **sí se pudo entrenar un clasificador satelital de cáñamo agrícola con datos parcelarios y medir su transferencia**. La limitación es que etiquetas administrativas de cáñamo no confirman una planta en terreno, no dicen si era cultivo legal o ilegal y no representan las plantaciones chilenas objetivo. Los tests temporales, regionales y en Chequia/Eslovenia ya se consultaron; dejan de ser pruebas ciegas para el siguiente ciclo. No se deben usar para elegir umbrales o bandas y luego presentarlos como evaluación independiente.

## 7. Sensores: oportunidades y límites

| Sensor | Resolución y bandas relevantes | Ventaja potencial | Límite para el problema |
| --- | --- | --- | --- |
| **WorldView-2** | Aproximadamente 1,85 m multispectral y 0,46 m pancromático al nadir; ocho bandas MS visibles–NIR | Permite delimitar parches pequeños y tiene más bandas VNIR que FASat | No tiene SWIR en la configuración multiespectral de ocho bandas; la respuesta usada aquí es una estimación de terceros; falta escena y calibración del caso objetivo. |
| **WorldView-3** | Aproximadamente 1,24 m VNIR, 0,31 m PAN y 3,7 m SWIR al nadir (productos comerciales pueden remuestrearse a 1,2/0,3/7,5 m); 8 VNIR y un producto SWIR separado con 8 bandas | Mejor resolución espacial y variedad espectral, con SWIR si se dispone del producto apropiado | El TIFF de ocho bandas cargado es VNIR, sin SWIR, y fue pan-sharpened. Los DN no son comparables directamente; el producto original MS y calibración aplicable importan. |
| **FASat-Charlie / NAOMI** | Cuatro bandas multiespectrales Azul/Verde/Rojo/NIR a 5,8 m y PAN a 1,45 m | Sensor chileno y archivo local de referencia disponible; permite explorar una vía nacional | Menos bandas multiespectrales; el ejemplo 1A requiere DIM/RPC, orden de canales y fórmula radiométrica verificados. La escena de referencia no es positiva. |
| **Sentinel-2** | B2/B3/B4/B8 a 10 m; red-edge, B8A, B11/B12 a 20 m; otras bandas a 60 m | Cobertura y series temporales útiles para seguimiento regional; ya existe flujo GEE | El tamaño de lote y mezcla de coberturas son críticos. No tiene detalle equivalente a WorldView/FASat para parcelas muy pequeñas. Los productos de 10 y 20 m no se deben tratar como si todos fueran de 10 m. |

Los valores son tamaños de píxel nominales o al nadir, no una garantía de ver una planta individual. Una plantación extensa puede ser detectable aunque las plantas no se resuelvan individualmente; un lote muy pequeño puede quedar mezclado con suelo y vegetación vecina. El pan-sharpening mejora apariencia/detalle visual de bandas, pero no crea por sí solo una medición multiespectral independiente con la resolución de PAN.

Sentinel-2 ya tiene una SRF oficial v5 publicada en agosto de 2026 para S2A/S2B/S2C; las simulaciones internas anteriores usaron v4.0 de 2024. Debemos fijar la versión que corresponda a la plataforma y producto de cada escena. El CSV GEE es una composición multitemporal y no guarda plataforma/producto por píxel, por lo que no se le puede asignar una respuesta exacta sólo a partir del sufijo heredado de la columna.

## 8. Radiometría y armonización

DN son cuentas digitales almacenadas. No son automáticamente radiancia ni reflectancia. La calibración transforma las cuentas con coeficientes asociados al sensor/producto; luego, según el objetivo, se puede calcular reflectancia en el techo de la atmósfera o reflectancia de superficie. Para comparar magnitudes entre sensores se necesita declarar unidades, versión de calibración, correcciones y condiciones de adquisición.

En WorldView-3, el `.IMD` de la escena aporta parámetros como `absCalFactor` y `effectiveBandwidth`; la conversión también depende del GAIN/OFFSET aplicable. El archivo cargado dice `radiometricLevel=Corrected`; ese campo, por sí solo, no identifica las unidades físicas almacenadas ni certifica que el TIFF sea reflectancia absoluta. La nota radiométrica de Maxar pide convertir a radiancia antes de análisis espectral y advierte sobre productos pan-sharpened, DRA o balanceados. En la escena disponible no se dispone de la calibración actual completa; aplicar una tabla pública antigua sin verificarla sería arriesgado.

Para el paquete `200015043812_01_P001_PSH`, el `.IMD` confirma `Multi-8`, `LV2A` y pan-sharpening (`UNB`), y sí incluye factores por banda. Aún no están confirmadas la unidad física de los píxeles, la versión de GAIN/OFFSET aplicable ni una conversión documentada a reflectancia. Se debe solicitar el producto multiespectral original sin pan-sharpen (`MUL`, si existe), además de la unidad declarada y la documentación vigente de calibración/procesamiento. No se debe sustituir esa evidencia por una tabla pública antigua sin verificarla.

La reflectancia TOA normaliza la radiancia por iluminación solar y geometría; la reflectancia de superficie añade una corrección atmosférica documentada. Si se quiere comparar magnitudes con bibliotecas de reflectancia, la unidad y la transformación de la imagen deben ser compatibles y quedar registradas. Mientras falte esa evidencia, se conserva el TIFF original y sus valores como DN; se permite inspección y exploración dentro de la escena, pero no presentar el CSV extraído como reflectancia ni como firma físicamente comparable entre sensores.

El `.DIM` FASat tiene información de calibración, pero la auditoría aún no cerró la correspondencia entre planos TIFF, bandas y fórmula. Sentinel-2 GEE usa en esta receta reflectancia escalada (`SR_HARMONIZED` dividida por 10.000) para bandas ópticas, pero falta conservar identificación de la plataforma y de las escenas que componen cada mediana.

**Camino de contingencia.** Si quien entrega la imagen no puede resolver o documentar la calibración, el proyecto no queda detenido. Conservaremos el TIFF original como DN y, si se conocen sensor, orden de bandas, georreferenciación y procesamiento, haremos una prueba exploratoria dentro de esa misma escena usando positivos y controles locales. Ese ensayo puede mostrar contraste relativo y generar un mapa de zonas candidatas para revisión; no requiere fingir una reflectancia. Sus resultados serán específicos de la escena y no demostrarán transferencia a otra fecha/sensor ni coincidencia física con una biblioteca. Si sólo se entrega una vista RGB/quicklook sin los datos multibanda originales, no alcanza para extraer firmas multiespectrales.

La armonización por sensor debe preservar datos originales y crear derivados versionados. No se resuelve normalizando cada imagen a ciegas: esa operación puede borrar diferencias útiles o crear comparabilidad aparente.

## 9. Limitaciones científicas principales

1. **La etiqueta “ilegal” no aparece en el espectro.** El clasificador puede buscar Cannabis/cultivo candidato; el estatus jurídico debe venir de fuentes externas con procedencia y autoridad propias.
2. **Las bibliotecas son de hojas y una sola clase botánica.** No hay allí un diseño de Cannabis y especies negativas medidas juntas en la misma escena o campaña.
3. **Colombia no tiene escala absoluta recuperable con la documentación disponible.** Es útil para forma y diversidad de Cannabis, no para reflectancia física directa.
4. **La similitud foliar no es separabilidad del dosel.** Hojas mezcladas con suelo, sombra, otros cultivos y atmósfera cambian el vector del píxel.
5. **Variedad, fenología y manejo importan.** Cultivares medicinales, cáñamo industrial y plantas al aire libre podrían diferir, aun siendo Cannabis sativa. No hay que suponer transferencia sin medirla.
6. **Los controles deben ser difíciles y locales.** Cultivos, malezas, vegetación nativa, matorral, suelo desnudo, invernaderos, sombra y cubiertas cercanas pueden producir falsos positivos.
7. **Cambios temporales y geográficos ya afectaron el piloto.** La inversión de una relación de NDVI entre campañas y la caída de resultados en Eslovenia muestran riesgo de cambio de dominio.
8. **Píxeles vecinos no son ensayos independientes.** Entrenar y evaluar con píxeles aleatorios de la misma parcela filtraría información del sitio y daría una impresión demasiado optimista.
9. **Las métricas del piloto no predicen precisión policial.** AUC no establece cuántas alertas serían verdaderas cuando la prevalencia sea baja. Se necesitan precisión, recall, falsos avisos por área/parcela, intervalos y carga de revisión.
10. **No hay suficiente evidencia para generalizar entre sensores.** Una salida Sentinel, WorldView y FASat puede requerir modelos o adaptadores separados. La banda equivalente no basta: cambian respuesta, escala, productos, geometría y ruido.

## 10. Estado por fase del plan

| Fase | Estado real | Qué está hecho | Qué falta para cerrar |
| --- | --- | --- | --- |
| **P0. Alcance** | Parcial | Objetivo satelital y módulo separado; ahora se aclara la visión futura de apoyo interinstitucional | Definir primero sensor, región, época, unidad de decisión y umbrales aceptables. Separar presencia de Cannabis de estatus legal y acordar gobernanza de ubicaciones sensibles. |
| **P1. Evidencia y factibilidad** | Mayormente completada para la hipótesis y el proxy Sentinel-2 | Auditorías de Colombia/Matros, inventario de negativos, SRF exploratorias, estudio Montesinho, CSV GEE y piloto EuroCrops | Obtener los valores Dryad si siguen siendo relevantes, cerrar licencias/procedencias de SRF de terceros y reunir escenas/etiquetas locales objetivo. |
| **P2. Protocolo y calidad** | Parcial | Se conservan grupos de planta y parcela; dataset de cáñamo v2 tiene splits; se documentó la entrada de escena y la extracción | Cerrar contrato de etiqueta botánica, campo legal separado, particiones para nuevos positivos y controles, y diseño estadístico ligado a los errores aceptables. No reutilizar tests ya abiertos. |
| **P3. Viabilidad por sensor** | Parcial | Integración de SRF y simulación Matros para Sentinel-2, WV-2, WV-3 y FASat | Sustituir perfiles provisionales por respuestas/productos adecuados cuando estén disponibles; fijar SRF v5 para S2 según plataforma; completar calibración y verificar productos reales por escena. |
| **P4. Evidencia foliar y bandas** | Parcial | Proximidad Cannabis–otras hojas y robustez de orden; pilotos con RF/XGBoost de cáñamo agrícola | Conseguir positivos y negativos compatibles para Cannabis objetivo; resolver confusión fuente/etiqueta y demostrar mejora frente a baselines por grupos independientes. |
| **P5. Puente hoja–dosel–imagen** | Parcial, falta el puente objetivo local | Transferencia de plantilla Matros a parcelas EuroCrops y flujo de polígonos/CSV en el módulo | Imágenes con Cannabis confirmado, productos radiométricos interpretables y controles contemporáneos en el mismo entorno. |
| **P6. Evaluación externa protegida** | No superada para el objetivo de apoyo policial | Hay métricas en test temporal, regional e internacional del proxy cáñamo | Congelar un candidato y reservar un sitio/campaña nuevos, con revisión independiente de etiquetas. Los tests ya utilizados no son ciegos ahora. |
| **P7. Integración/uso operativo** | No iniciada deliberadamente | Módulo experimental aislado y separado de cerezo | Validación externa, criterios institucionales, seguridad, auditoría, revisión humana, documentación y decisión formal de integración/despliegue. |

No tiene sentido expresar el avance como un porcentaje único: completar SRF no equivale a completar validación externa. Para **localizar plantaciones ilícitas de forma fiable**, no se ha superado aún la puerta P6 y no hay modelo operacional objetivo.

## 11. Qué y cuánto falta

### 11.1 Para demostrar que el flujo funciona

- Una imagen multibanda real con metadatos y sensor identificables.
- Un polígono positivo que tenga evidencia independiente de presencia de Cannabis y varios controles claramente descritos.
- Extracción reproducible de píxeles con procedencia, unidad, bandas y etiqueta.

Esto demuestra captura y extracción. Una sola parcela positiva no demuestra generalización.

### 11.2 Para el primer demostrador de clasificación local

- Seleccionar **un sensor y una región**. WorldView-3 es buen candidato si se entrega el original multispectral y la calibración; Sentinel-2 puede complementar con historia temporal; FASat requiere resolver metadatos y producto.
- Crear varios polígonos de cultivo confirmado y controles locales de otras especies/coberturas. Como meta práctica inicial del módulo, se propusieron al menos **10 parcelas independientes por clase**. Esto sirve como punto de partida del piloto, no como mínimo universal, ni garantiza que RF/XGBoost generalicen.
- Separar por parcela/sitio. Ningún polígono o su vecindario debe aparecer a la vez en entrenamiento y prueba.
- Probar Random Forest/XGBoost junto a un baseline simple y firmas/índices compatibles. Mantener taxón de cada negativo para localizar las confusiones.
- Evaluar en parcelas completas no usadas al ajustar bandas, umbral o hiperparámetros.

### 11.3 Para apoyo institucional reproducible

Además del piloto local hacen falta múltiples ubicaciones y fechas, diversidad de cultivares/etapas, controles difíciles de la región, más de una condición ambiental y un conjunto externo nuevo. El número se debe calcular después de acordar: prevalencia esperada de candidatos, unidad de alerta, recall requerido, tasa máxima de falsas alertas, precisión de intervalos y costo de revisión. Dar ahora un número mayor como “suficiente” sería inventarlo.

Para cada sensor se necesitarán escenas y etiquetas que cubran el dominio en que se pretende usarlo. Es preferible certificar un primer modelo por sensor antes de prometer un modelo general. Las máscaras para U-Net o anotaciones de objetos para YOLO sólo se justifican más adelante, cuando haya muchas escenas y límites de plantación anotados; por ahora el primer baseline tabular RF/XGBoost es más sencillo de auditar.

### 11.4 Evidencia que falta hoy

| Necesidad | Disponible | Falta |
| --- | --- | --- |
| Cannabis objetivo en imagen | Firmas foliares y etiquetas de cáñamo administrativo en Europa | Parcelas de la zona objetivo con presencia botánica confirmada, coordenadas/fecha asociables a la imagen y nivel de certeza documentado |
| Negativos | 15 especies en hojas; 19 cultivos del CSV GEE; cuatro cultivos en EuroCrops | Controles satelitales locales, cercanos y de la misma campaña/producto, incluyendo especies que puedan parecerse |
| Imágenes | Un WV-3 VNIR y un paquete FASat de referencia/formato; Sentinel-2 GEE | Escenas objetivo con datos de producto, calibración, calidad, georreferenciación y autorización de uso |
| Mediciones comparables | Matros calibrado; perfiles SRF exploratorios | Normalización resoluble para Colombia; SRF/productos definitivos; pares de campo/hoja/canopia/imagen para estimar el salto de escala |
| Evaluación | Tests de cáñamo por año, región y país ya analizados | Nuevo test externo de plantaciones objetivo, congelado antes de ajustar el modelo |
| Legalidad | Visión futura de apoyo institucional | Fuente externa autorizada que establezca status legal, separada del resultado espectral y del juicio del modelo |

### 11.5 Tres pruebas para demostrar avance

El plan original enumera experimentos científicos A–H y fases P0–P7. Para una demostración preliminar, se pueden explicar como tres pruebas encadenadas. Las salidas descritas abajo son **resultados que se buscarán**, no hallazgos ya obtenidos. Las bibliotecas de hojas no se concatenan con píxeles como si fueran la misma medición: primero ayudan a formular hipótesis; el dataset para entrenar se construye con píxeles o parcelas de imágenes reales.

#### Prueba 1. Compatibilidad y separabilidad de firmas por sensor

**Objetivo.** Determinar qué parte de las firmas de Cannabis y de las especies comparadoras permanece visible al integrar los espectros foliares con las respuestas espectrales (SRF) de cada sensor, y qué especies podrían confundirse.

**Trabajo previsto.** Auditar por separado Colombia y Matros; conservar grupos de planta y unidades; integrar sólo las longitudes de onda cubiertas por una SRF identificada y versionada; comparar bandas comunes y distancias/separabilidad entre Cannabis y especies negativas. Se deben contrastar aproximaciones de SRF con curvas oficiales del sensor/producto antes de elevar conclusiones.

**Requisitos pendientes.** Matros cubre VNIR y SWIR y se puede usar en análisis de reflectancia según la documentación auditada. Colombia llega aproximadamente a 890 nm, cubre el visible y el NIR, pero no el SWIR; además, tiene valores normalizados cuya fórmula y escala absoluta no están disponibles. Por ahora sirve para estudiar forma y variación relativa, no para comparar magnitudes como reflectancia. También falta cerrar procedencia/licencia y versión de varias SRF, especialmente las aproximaciones de WorldView y FASat.

**Resultado preliminar esperado.** Una matriz de cobertura y compatibilidad biblioteca×sensor×banda, con bandas no soportadas marcadas, especies más próximas y sensibilidad al sensor. Ya existen simulaciones Matros y comparaciones foliares parciales, incluida la proximidad de algunas especies a Cannabis en Sentinel-2. Esto no identifica píxeles de Cannabis ni produce una probabilidad de detección.

#### Prueba 2. Detección exploratoria de zonas candidatas en una imagen WV-3 real

**Objetivo.** Comprobar si una parcela de Cannabis confirmada deja una señal que permita destacar zonas candidatas en una imagen WV-3 real, y medir cuánto se confunde con vegetación y coberturas cercanas. Esta es la prueba de concepto que podría producir una demostración práctica para revisar con una imagen objetivo.

**Trabajo previsto.** Emparejar cada polígono con la escena exacta; verificar bandas, CRS/RPC, alineación, resolución, máscara de nodata, sombra/nubes y unidad radiométrica; extraer muestras por píxel con procedencia; comparar la parcela positiva con controles negativos próximos y revisar si un método exploratorio puede resaltar regiones con respuesta parecida. Si la imagen sólo está disponible en DN, se puede probar discriminación relativa dentro de esa escena, usando las mismas bandas y procesamiento; los resultados se describirán como específicos de esa escena, sin convertir DN a reflectancia ni afirmar transferencia física a otras capturas. La biblioteca foliar se usa como referencia interpretativa, no como sustituto de estas muestras.

**Requisitos pendientes.** Se necesita una imagen que cubra una plantación objetivo, fecha/ubicación vinculables, evidencia botánica documentada y controles negativos representativos. La escena `200015043812_01_P001_PSH` que ya se revisó es **VNIR Multi-8**, no una escena confirmada de Cannabis; sirve para verificar el formato y el flujo, no como positivo. Para el primer ensayo WV-3 se puede partir con VNIR: las bandas visible, red-edge y NIR pueden mostrar contraste de vegetación y estructura del dosel, aunque no se debe asumir que separen Cannabis de otras plantas. SWIR no es un requisito para iniciar: es un complemento que se probaría si existe una escena SWIR de la misma zona/fecha, con registro espacial y metadatos; su muestreo espacial es más grueso que VNIR (3,7 m nativo y algunos productos se entregan remuestreados a 7,5 m), por lo que puede mezclar más coberturas en parcelas pequeñas. Para comparaciones físicas entre escenas o con bibliotecas, hay que conocer si los píxeles son DN, radiancia TOA, reflectancia TOA o reflectancia de superficie, y registrar la calibración aplicada. En WV-3 pedir el producto `MUL` VNIR sin pan-sharpen si está disponible, los GAIN/OFFSET por banda vigentes y su versión, además de la fórmula/unidad entregada. `absCalFactor` y `effectiveBandwidth` del IMD son necesarios para la conversión publicada, pero no reemplazan esos GAIN/OFFSET; `Corrected` no equivale a reflectancia. Si el proveedor no puede dar la calibración, aún se puede probar la respuesta relativa dentro de una sola escena siempre que se conozcan bandas, georreferenciación y procesamiento, manteniendo DN y sin usar el resultado como equivalencia física entre sensores. En un TIFF pan-sharpened se añade cautela porque el procesamiento puede alterar la relación espectral. La escena FASat aportada es sólo de referencia, y el CSV GEE O’Higgins no contiene Cannabis.

**Resultado preliminar esperado.** Una visualización WV-3 con polígonos etiquetados, bandas/zonas candidatas resaltadas, firmas por parcela y gráficos de variación/solapamiento frente a controles. Se informará si la imagen contiene señal útil en esa escena, qué coberturas se confunden y qué calidad de evidencia la respalda. Un resultado positivo sólo demostraría una señal exploratoria local en esa escena; un resultado negativo o alto solapamiento también es útil y podría indicar que VNIR/producto/escala no bastan por sí solos o que hacen falta bandas/fechas/controles distintos.

#### Prueba 3. Entrenamiento y evaluación de un modelo preliminar

**Objetivo.** Medir si un modelo puede distinguir Cannabis confirmado de controles en el dominio local y si las bibliotecas aportan información adicional a las bandas/índices de imágenes reales.

**Trabajo previsto.** Construir un dataset nuevo por píxel/parcela a partir de las escenas etiquetadas; comparar un baseline simple y modelos Random Forest/XGBoost; contrastar, cuando unidades y bandas lo permitan, un modelo con variables de imagen frente a otro que incorpore una característica derivada de similitud espectral. Separar entrenamiento y evaluación por parcela/sitio y, cuando haya datos, por fecha. Congelar preprocesamiento, variables y umbral antes de consultar un conjunto externo reservado.

**Requisitos pendientes.** Etiquetas positivas y negativas con certeza y procedencia, suficientes parcelas independientes, orden de bandas/procesamiento conocido y controles de especies parecidas. Un piloto local puede comenzar con DN de un mismo producto y escena; para comparar fechas/sensores o validar magnitudes espectrales se requieren productos radiométricos interpretables. También hace falta una partición externa no usada para elegir bandas, hiperparámetros o umbral. Diez parcelas independientes por clase pueden servir como meta inicial para probar el flujo, pero no garantizan precisión estadística ni uso operativo. Dividir píxeles al azar dentro de una misma parcela produciría una evaluación engañosa.

**Resultado preliminar esperado.** Un prototipo por sensor y un mapa de zonas candidatas para revisión, junto con matriz de confusión, precision, recall, PR-AUC y falsas alarmas por parcela/superficie, con resultados separados por especie negativa y sitio. Si la muestra sólo permite una demostración interna, se declarará como tal; una puntuación del modelo no demuestra legalidad ni constituye una alerta operativa.

**Estado actual de las tres pruebas.** La Prueba 1 está parcialmente desarrollada en el dominio foliar y necesita cerrar escalas y SRF. La Prueba 2 se podrá iniciar como detección exploratoria específica de escena cuando llegue una WV-3 que cubra una plantación Cannabis verificada y se dibujen controles comparables; puede comenzar con VNIR y valores DN, aunque eso limita la conclusión a la escena y no reemplaza la calibración para comparar sensores. La imagen WV-3 que ya se revisó es de referencia, no una plantación confirmada, y es pan-sharpened. La Prueba 3 no tiene aún un dataset objetivo apto para evaluación: el piloto EuroCrops demuestra el flujo con cáñamo agrícola europeo, no la detección de plantaciones ilícitas. Por tanto, hoy se puede mostrar el análisis espectral previo y el módulo de captura; con la imagen real se intentará demostrar si hay una señal candidata local, sin prometer de antemano que aparecerá ni presentarla como detector validado.

## 12. Próximas etapas recomendadas

1. **Actualizar el alcance P0** con la meta “ubicar plantaciones candidatas de Cannabis sativa para revisión institucional”, y mantener “ilegal/permitida/desconocida” como atributo externo. Acordar sensor piloto, región, escala de alerta, errores aceptables y manejo de coordenadas.
2. **Recibir la escena real objetivo** y su paquete completo: raster original, sidecars, producto, fecha, resolución, CRS, unidades, transformaciones y hashes. Para WV-3, preferir las bandas multispectrales originales sin pan-sharpen para extraer firmas; conservar la versión pan-sharpened para interpretación visual.
3. **Hacer intake y control de calidad** antes de etiquetar: CRS/RPC, registro entre bandas, nodata, nubes/sombras, saturación, escala, calibración y cobertura del producto sobre polígonos.
4. **Anotar parcelas con evidencia separada:** Cannabis confirmado por referencia de terreno/fuente autorizada; otra especie concreta; otra vegetación; suelo/infraestructura; desconocido. Guardar quién/qué fuente confirmó, fecha y confianza. No llamar “confirmado” a una interpretación visual solamente.
5. **Construir el dataset de imagen:** exportación por píxel con metadatos, luego agregación o decisión por parcela. La unidad independiente para evaluar es parcela/sitio, no cada píxel. Mantener el CSV O’Higgins como referencia de cultivos/negativos Sentinel potenciales, no como positivo Cannabis.
6. **Entrenar y comparar un piloto por sensor:** RF, XGBoost y un baseline; realizar validación interna agrupada; reservar un sitio/fecha antes de mirar resultados. Congelar bandas, preprocesamiento y umbral antes del test.
7. **Medir errores en términos de revisión:** precisión, recall, matriz de confusión, falsas alarmas por número de parcelas o superficie, resultados por especie/sitio/fecha, incertidumbre y cobertura fuera de dominio. No usar AUC aislada como autorización.
8. **Ampliar a otros sensores** sólo con datos comparables y pruebas externas nuevas. Definir modelo por sensor o validación multisensor; no concatenar DN sin calibración.
9. **Evaluar integración institucional** sólo después de la puerta externa: roles, controles de acceso, registro de auditoría, revisión humana, protocolo de actualización y condiciones para retirar el modelo si cambia el dominio.

## 13. Conclusión

Las firmas que ya tenemos sí sirven para **entender qué señales podrían distinguir Cannabis y qué especies podrían confundirse**, y para predecir qué bandas merece la pena examinar en cada satélite. La evidencia cuantitativa actual da una respuesta matizada: algunas especies quedan próximas en las bandas simuladas, y la plantilla foliar de Matros transfiere de manera irregular a parcelas satelitales. Es un motivo para seguir, no una prueba de detección.

El piloto EuroCrops demuestra que podemos crear datasets parcelarios, entrenar modelos y medir transferencia temporal/geográfica con Sentinel-2. Sus aciertos y errores también muestran que un resultado aceptable dentro de un país puede debilitarse en otro. Pero su etiqueta es cáñamo agrícola y no legalidad; no valida el uso chileno propuesto.

La primera demostración de interés para el usuario requiere una escena real de plantación conocida, anotaciones verificables y controles locales. Para una herramienta futura de policías y CEN se necesita mucho más: una prueba externa nueva y representativa, umbrales acordados antes del test, control de falsas alertas, procedencia completa y revisión humana. El modelo puede ayudar a encontrar **dónde mirar**; la evidencia actual no permite afirmar que ya pueda identificar una plantación ilegal.

## 14. Artefactos del proyecto y referencias

### Informes y artefactos locales

- [Estado y fases del proyecto](../PROJECT_STATUS.md).
- [Plan científico y tecnológico v1](PLAN_TRABAJO_V1.md).
- [Inventario y compatibilidad de SRF](SENSOR_SRF_COMPATIBILITY_2026-12-16.md).
- [Resultado foliar Cannabis–Montesinho](RESULTADO_EXPLORATORIO_S2_CANNABIS_MONTESINHO_2026-12-15.md).
- [Robustez de comparación foliar](ROBUSTEZ_FOLIAR_S2_2026-12-15.md).
- [Piloto satelital de cáñamo](HEMP_SATELLITE_PILOT_2026-12-15.md).
- [Comparabilidad del CSV GEE y bibliotecas](GEE_MULTISPECIES_COMPARABILITY_2026-12-15.md).
- [Auditoría del WV-3 y radiometría](WV3_BAND_ORDER_AND_RADIOMETRY_2026-12-19.md).
- [Producto FASat de referencia](FASAT_REFERENCE_PRODUCT_AUDIT_2026-12-16.md).
- [Contrato de recepción de escenas](SCENE_INTAKE_CONTRACT_V0.md).
- [Especificación del módulo de investigación](CANNABIS_RESEARCH_MODULE_V0.md).
- Artefactos y modelos de cáñamo se encuentran en `experiments/spectral/audit-results/` y `experiments/spectral/models/`; son de investigación, no producción.

### Fuentes externas

- ESA/Copernicus, [Sentinel-2 Product Specification Document 15.1](https://sentinels.copernicus.eu/documents/d/sentinel/sentinel-2-products-specification-document-15_1): bandas y resoluciones espaciales de MSI.
- ESA/Copernicus, [actualización SRF Sentinel-2 v5.0](https://sentinels.copernicus.eu/-/sentinel-2-spectral-response-functions-update), publicada el 20 de agosto de 2026 para S2A/S2B/S2C.
- Maxar/DigitalGlobe, [Radiometric Use of WorldView-3 Imagery](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf): conversión radiométrica y precauciones para productos pan-sharpened.
- U.S. Geological Survey, [System Characterization Report on the WorldView-3 Imager](https://pubs.usgs.gov/of/2021/1030/i/ofr20211030i_ver1.1.pdf).
- DigitalGlobe, [ficha técnica WorldView-2](https://www.mass.gov/doc/digital-globe-worldview-2-data-sheet-0/download): ocho bandas multiespectrales, resolución nominal aproximada 1,85 m.
- Centro de Estudios Estratégicos y Aeroespaciales de Chile, [características de FASat-Charlie/NAOMI](https://2.fach.mil.cl/ceea/documentos/anuarios/ANUARIO_2017.pdf): cuatro bandas multiespectrales y resolución publicada de 5,8 m.
- Fuerza Aérea de Chile, [FASat-Charlie a 15 años y el desarrollo espacial nacional](https://fach.mil.cl/fasat-charlie-15-anos-de-historia-tecnologia-y-compromiso-con-chile), publicado el 16 de diciembre de 2026. Describe la trayectoria del sistema y el papel futuro del CEN; no demuestra acceso al producto ni colaboración específica para este proyecto.
- Houmi, Mohamadi y Balz (2018), [método hiperespectral para detectar plantaciones de Cannabis](https://isprs-archives.copernicus.org/articles/XLII-3/547/2018/isprs-archives-XLII-3-547-2018.html): estudio con EO-1 Hyperion, parcelas conocidas y zonas negativas. Apoya la factibilidad como hipótesis bajo un diseño concreto, no valida nuestros sensores/datos.
- EuroCropsV2, [dataset JRC](https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/EuroCropsV2/) y [licencia CC BY 4.0](https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/EuroCropsV2/copyright.txt).

### Método y cautelas

Este informe sintetiza auditorías reproducibles del repositorio, reportes de experimentos existentes y fuentes técnicas externas revisadas hasta el 21 de diciembre de 2026. No vuelve a entrenar modelos, no reabre como ciego ningún test ya evaluado y no convierte la etiqueta administrativa de cáñamo en verdad de terreno. Las cifras reportan sus unidades reales: espectros/grupos foliares, parcelas y filas. No se publican coordenadas de cultivos.
