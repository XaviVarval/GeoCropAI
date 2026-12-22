# Revisión crítica y mejoras del plan

Fecha: 2026-12-12. Artefacto evaluado: [plan inicial v0](PLAN_INICIAL_V0.md), derivado del documento del usuario. Resultado: [plan mejorado v1](PLAN_TRABAJO_V1.md), pendiente de discusión.

Método: consulta del grafo y comprobación de fuentes de código localizadas; lectura del README de Colombia; comprobación bibliográfica limitada; rúbrica ECC `scientific-thinking-scholar-evaluation`; revisión adversarial independiente requerida por ECC `blueprint`. No se realizaron experimentos ni una revisión sistemática de literatura. Los juicios siguientes evalúan el diseño, no la precisión de un modelo ni la calidad numérica de los CSV.

## Dictamen

El proyecto es razonable como investigación de viabilidad. La propuesta v0 reconoce riesgos importantes, pero su secuencia deja tarde la comprobación de negativos comparables, imágenes y referencias externas. La v1 adelanta esas dependencias y separa tres hipótesis: hoja, bandas simuladas e imagen real. Eso mejora el diseño; la disponibilidad y calidad de datos siguen sin demostrarse.

## Hallazgos y tratamiento

| Prioridad | Hallazgo | Cambio en v1 | Pendiente para ejecutar |
| --- | --- | --- | --- |
| Crítica | Especie y procedencia pueden quedar perfectamente confundidas | Matriz especie×dominio, controles y rechazo de afirmación botánica si no hay contraste comparable; negativos pasan a P1 | Inventario de otras especies y adquisiciones comparables |
| Crítica | La evaluación externa depende de disponibilidad sin ligar el bloqueo al uso previsto | Alcance en P0; reserva y jerarquía de independencia en P2; referencia sin conocer predicciones; P6 obligatoria para operación | Región, unidad, imágenes, referencia y grupos externos suficientes |
| Alta | Normalización sin fórmula puede destruir correspondencia radiométrica | Admisión diferenciada: reflectancia trazable, transformación conocida o magnitud no resuelta. Forma espectral interna no se presenta como reflectancia absoluta | Raw/factores/fórmula de Colombia y trazabilidad de Matros |
| Alta | Centro de banda dentro del rango no garantiza SRF cubierta | Fracción de SRF cubierta, límites e incertidumbre por banda; rechazo de extrapolación no justificable | Curvas oficiales, variantes, versiones y tolerancias |
| Alta | El salto hoja→satélite no tenía experimento puente obligatorio | P5 explícita: dosel, fondo, mezcla, resolución, fecha y georreferenciación | Datos de campo/imágenes; simulación sola no satisface la puerta |
| Alta | La selección de modelos/CSI y la incertidumbre estaban poco delimitadas | Selección anidada o ajuste/evaluación separados, grupos independientes, CSI dentro de desarrollo, calibración y posprocesamiento congelados | Tamaño de muestra, folds y precisión de intervalos tras P1 |
| Alta | Cuatro sensores y salida indefinida pueden dispersar esfuerzo | Primer piloto binario; sensor elegido por evidencia disponible; multiespecie/multisensor como capacidad progresiva | Acordar D1–D3 con el usuario |
| Crítica para ejecutar | Métricas sin regla de éxito permiten elegir retrospectivamente el resultado favorable | Métrica primaria, coste de falsos avisos, reglas con intervalos y salidas continuar/replantear/detener/inconcluso | Valores numéricos, recursos y primer tramo, D4–D5 |

Los ocho puntos fueron contrastados con la revisión independiente. Los cambios de diseño están incorporados. Las últimas columnas permanecen abiertas: una propuesta mejor escrita no reemplaza evidencia ni acuerdos.

## Mejoras técnicas adicionales

1. **Contrato real del proyecto.** El código incluye 50 y 60 variables de cerezo y soporte multiclase. Se evita planificar sobre una descripción de noviembre limitada a 50 variables/binario.
2. **Límite modular acordado.** La línea espectral será un módulo autónomo dentro de GeoCropAI, no una extensión de los contratos del cerezo. Tendrá modelos de datos, pipeline y perfiles de sensor propios. Podrá compartir infraestructura o motores genéricos sólo mediante interfaces/adaptadores compatibles.
3. **Fuga por repetición.** El reparto por filas de `DatasetLoader` no se adopta como evaluación experimental. Esto no demuestra que todas las rutas Studio tengan el mismo defecto: se deberá revisar cada ruta seleccionada.
4. **Transformaciones distintas, contrato común.** La firma hiperespectral necesita integración de bandas; la imagen de ese sensor ya las contiene. Se sustituye la interpretación de «misma transformación» por magnitud y features compatibles, más aplicación idéntica de los pasos aprendidos.
5. **Cobertura y temporalidad.** Ni SWIR ausente ni stacks temporales de cerezo pueden construirse como si fueran información observada en las firmas foliares.
6. **Infraestructura.** Docker y los nuevos módulos quedan subordinados al protocolo; no se confunde entorno reproducible con validación científica.
7. **Gobernanza de geolocalización.** La pregunta afecta cultivos y coordenadas que pueden ser sensibles. La v1 agrega a P0/P1 el uso autorizado de datos, la normativa aplicable y criterios de acceso/retención/publicación espacial.
8. **Combinación de las dos bibliotecas.** Crear un catálogo maestro trazable, conservar la procedencia y analizarlas por separado primero. Comparar su soporte común; ajustar cualquier escalado estadístico dentro de cada partición. Un modelo conjunto queda condicionado a unidades compatibles y control del efecto de fuente. Ambas bibliotecas aportan Cannabis; se requieren negativos comparables para demostrar separación interespecie.
9. **Alineación espectral.** La grilla común es sólo alineación numérica; no resuelve diferencias de ancho de banda/respuesta de los instrumentos. La v1 ahora distingue esa comparación de la integración de cada medición nativa con SRF.
10. **Contratos del dominio.** A petición del usuario, no forzar compatibilidad de features con cerezo. P2 diseña contratos espectrales propios; la conexión con GeoCropAI ocurre mediante límites explícitos.

## Rúbrica de evaluación del v0

Escala subjetiva de calidad de la propuesta: 1 insuficiente, 3 utilizable con brechas, 5 completo para su propósito. No es una puntuación de viabilidad científica. Confianza: media; los datos aún no se auditan.

| Dimensión | Valor | Fundamento y corrección |
| --- | ---: | --- |
| Pregunta y contribución | 4/5 | Viabilidad bien formulada; v1 fija niveles de afirmación y alcance piloto |
| Literatura y contexto | 2/5 | Verificación bibliográfica limitada; P1 incluye revisión dirigida y comparables |
| Metodología | 3/5 | Controles básicos presentes; faltaban puertas de transferencia y reglas de decisión |
| Datos y evidencia | 2/5 | Archivos localizados, comparabilidad y negativos pendientes; v1 evita tratarlos como resueltos |
| Análisis | 3/5 | Métricas y agrupación propuestas; v1 detalla selección, calibración y muestreo |
| Resultados e interpretación | N/A | No existen resultados nuevos; no corresponde puntuar rendimiento |
| Limitaciones | 4/5 | Reconocidas; v1 las conecta a decisiones que bloquean o acotan afirmaciones |
| Estructura | 4/5 | Secuencia clara; v1 adelanta dependencias críticas |
| Citas | 2/5 | Una referencia y evidencia local; la cobertura bibliográfica sigue abierta |

No se calcula un promedio: ocultaría que varias dimensiones dependen de evidencia externa. La v1 es adecuada para acordar el trabajo, no para afirmar eficacia del sistema.

## Decisiones que requieren revisión conjunta

El usuario debe definir con nosotros la unidad y ámbito de aplicación, inventario de datos comparativos, sensor piloto, criterios de utilidad y recursos. Se recogen como D1–D5 en el plan. El primer tramo propuesto es la auditoría de evidencia y el diseño del protocolo; no el entrenamiento ni la integración.

## Evidencia y fuentes

- [Documento original preservado](PROPUESTA_USUARIO_2026-12-12.md), SHA-256 `6209E23A87BD201A67134A15F0673E9DC02667E5D77645E310AC33C5523F926A`.
- `Biblioteca Espectral/readme db-_aver_nom.txt`: descripción de Colombia; la fórmula de normalización sigue sin constar.
- [Matros et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10564378/): alcance intraespecie; no utilizar como validación satelital interespecie.
- [SRF Sentinel-2, fuente oficial](https://sentinels.copernicus.eu/-/sentinel-2-spectral-response-functions-update): necesidad de perfiles trazables/versionados.
- [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881): validación para datos con estructura espacial, temporal o jerárquica.
- Código y grafo: rutas concretas en la tabla de evidencia de v1; ninguna presencia estructural se interpreta como prueba funcional.
