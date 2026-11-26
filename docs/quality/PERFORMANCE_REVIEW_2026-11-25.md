# Revisión de rendimiento — 2026-11-25

## Carga por extensión y mediciones posteriores

- El visor consulta la extensión visible para capas vectoriales medianas y
  grandes (3.000 geometrías o 4 MiB). Se construye una caché GeoPackage
  indexada en `data/viewport_cache` del volumen Docker, en segundo plano. La
  primera preparación informa su progreso. El presupuesto del mapa se reparte
  entre las capas activas: hasta 4.000 geometrías y 4 MiB por vista, con un
  máximo de 2.000 geometrías y 2 MiB por capa y tres consultas simultáneas. Si una vista
  supera el presupuesto, GeoCrop dibuja la parte disponible e indica que es
  parcial; al acercar o mover el mapa consulta esa zona de nuevo. La geometría
  se simplifica solo para dibujar a la escala visible. Capas vectoriales
  contiguas comparten un canvas, y etiquetas/selección por entidad se activan
  hasta 1.000 geometrías cargadas. Los filtros/recuentos
  indican que operan sobre las geometrías cargadas; descargas, evaluaciones,
  CSV y modelos siguen usando los archivos fuente completos.
- El índice se invalida al cambiar la identidad, el tamaño o las fechas del
  archivo. La construcción usa bloqueo entre procesos, una cola limitada y
  una comprobación de espacio. La caché es derivada: se puede eliminar con la
  aplicación detenida y se volverá a generar; su cuota prevista es 6 GiB.
- En la capa real de 334.803 polígonos, la construcción tomó 40,64 s y el
  proceso de prueba alcanzó 90.144 KiB de RSS máximo; el índice ocupa 269 MiB.
  Una extensión pequeña devolvió 5.336 entidades en 0,70 s. Se preparó esa
  caché en el volumen local para la capa ya existente.
- Tras aumentar el presupuesto visual, una consulta a toda la extensión de la
  misma capa devuelve 6.000 geometrías, 2,93 MB serializados y marca el
  resultado como parcial en 2,13 s en el contenedor local. La geometría
  simplificada redujo el cuerpo de 3,11 MB a 2,93 MB; el tiempo aumentó cerca
  de 0,4 s frente a no simplificar, por lo que se limita la simplificación a
  geometrías con más de 64 vértices. Esta medida cubre API e indexación, no el
  pintado real de Leaflet ni el equipo del usuario.
- Chromium headless, 1.200 × 800, sin teselas y con caché local: el GeoJSON
  completo requirió 780 ms de lectura, 1.070 ms de análisis, 4.015 ms para
  montar Leaflet y 2.002 ms hasta el siguiente pintado (7,87 s en total). La
  consulta pequeña ya preparada transfirió 3.017.500 bytes y requirió 25, 18,
  100 y 51 ms respectivamente (194 ms en el navegador, más consulta de 0,70 s).
  Son mediciones locales de una vista, no una garantía de tiempo en producción.
- El índice de coordenadas TESSERA reutiliza la información de duplicados entre
  pasadas. Con 100.000 filas sintéticas el pico de `tracemalloc` en esa fase
  bajó de 40,87 a 15,77 MiB y la mediana de 3 ensayos de 4,73 a 3,68 s;
  el RSS total y el coste de consultar embeddings no están incluidos.
- Entrenamientos y predicciones nuevos emiten tiempos en logs: lectura,
  búsqueda, ajuste y guardado para entrenamiento; lectura raster, llamadas al
  modelo, vectorización y escritura para predicción. Los intervalos de progreso
  se rotulan como tales, pues pueden incluir varias operaciones y no deben
  sumarse a los tiempos internos. Para diagnósticos: `docker compose logs api`.
- Prueba temporal con el CSV TESSERA real del proyecto (48.292 filas, 188
  variables), LightGBM binario, 30 árboles, 2 hilos, sin búsqueda ni calibración:
  lectura y preparación 2,79 s, ajuste final con métricas de entrenamiento
  1,65 s, guardado 0,002 s, total 6,33 s y RSS máximo 481.012 KiB. El archivo
  temporal del modelo se eliminó al terminar. Esta configuración no es
  comparable con el entrenamiento histórico de 41 minutos, que exploró
  configuraciones y pliegues; tampoco se promovió como modelo del proyecto.
- Con ese modelo temporal y una ventana central real de 256 × 256 del TIFF
  TESSERA de 188 bandas: 65.536 píxeles válidos, lectura 1,276 s, inferencia
  0,052 s y extracción de geometrías 0,014 s; el proceso completo, incluido el
  entrenamiento previo, alcanzó 745.012 KiB de RSS. Es una sola ventana con
  caché y configuración específicas, no una predicción completa ni una
  comparación de precisión. En esa muestra dominó la lectura del raster.
- Se ejecutaron 55 pruebas de índice espacial, autorización de la ruta,
  TESSERA, entrenamiento, cancelación y resultados raster. Un test en Chromium
  verificó preparación en curso, consultas al mover/acercar y ausencia de una
  descarga completa usando una API simulada. En la API desplegada se verificó
  la capa real por acceso interno autorizado y el rechazo HTTP 401 sin sesión.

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
- El build web más reciente produjo 150,19 KiB de JavaScript y 19,64 KiB de CSS comprimidos. El archivo JavaScript sin comprimir es de 508,89 kB y activa el aviso de Vite de 500 kB; el tamaño inicial no es la principal causa observada de los cierres, donde la cantidad de geometrías cargadas merece más atención.
- No había jobs activos al revisar la base. No se ejecutaron entrenamientos ni predicciones para no confundir un benchmark con las operaciones del usuario.

## Cambios aplicados al visor

1. Se estabilizó el callback de selección de entidades. Antes cambiaba de identidad en cada render de `Workspace`, por lo que invalidaba `memo(MapLayerRenderer)` en todas las capas visibles. Ahora la identidad permanece estable durante actualizaciones no relacionadas.
2. Las solicitudes simultáneas del mismo GeoJSON comparten una promesa. Al abrir el proyecto, el cargador inicial y la selección automática de la capa de referencia podían solicitar la misma capa antes de que terminara la primera descarga.
3. Al cambiar de proyecto se vacían los GeoJSON, filtros y previews anteriores; se revocan las URLs de blobs. Las respuestas de cargas anteriores no se incorporan al nuevo proyecto.

Estas mejoras eliminan trabajo duplicado y retención de datos entre proyectos. No se atribuye un porcentaje de aceleración porque Chrome no está instalado en este entorno y no se pudo capturar una traza de interacción.

## Seguimiento por retroalimentación de uso — 2026-11-25

- La capa `Polígonos por especie · f6cb599f` del proyecto 17 contiene 334.803
  entidades y ocupa 165.332.652 bytes. Su extensión completa supera el límite
  intencional de 10.000 entidades por consulta; una vista de unos pocos
  kilómetros devolvió 5.336 entidades y 3.017.500 bytes. El mensaje no estaba
  contando otras capas activas: se aplica por capa y por extensión visible.
- Los registros de la API mostraron una consulta de viewport rechazada por
  tamaño y una solicitud posterior `GET /content` con respuesta 200. En esa
  versión, la interfaz ofrecía un botón para cargar los 158 MiB completos. Los
  registros confirman que la ruta de descarga completa se ejecutó en esa
  sesión; no hay una traza del navegador que permita atribuir por sí sola el
  cierre de la pestaña a ese evento. La respuesta espacial anterior de 5.336
  polígonos y 3,0 MB también excedía un presupuesto razonable de dibujo para
  equipos modestos, aunque estuviera bajo el límite anterior.
- Ajuste actual: el visor nunca carga el GeoJSON completo para dibujar capas
  grandes. Limita geometrías y bytes por vista, distribuye el presupuesto entre
  capas, restringe a tres solicitudes simultáneas y entrega un resultado
  parcial visible con aviso cuando se alcanza el límite. La simplificación
  opera solo sobre la respuesta de visualización; la fuente no se modifica.
  Para predicciones, un raster asociado sigue sirviendo como alternativa cuando
  el servidor no puede preparar una vista vectorial.
- Se validó la capa real 112 del proyecto 17 con su extensión completa. El
  backend devolvió 6.000 de las 334.803 entidades y el estado parcial esperado.
  No se pudo abrir Chrome/Chromium en este entorno (`/opt/google/chrome/chrome`
  no existe), por lo que aún falta medir fluidez y estabilidad en el navegador
  del usuario.

## Comparación de arquitectura con GeoRisk

- GeoRisk sirve TIFF como teselas XYZ PNG de 256 × 256 en EPSG:3857. Rasterio
  lee únicamente la ventana visible usando `WarpedVRT`, mientras el mapa usa
  un quicklook para la vista general y activa alta resolución bajo demanda.
  GeoCrop usa actualmente un preview raster único de hasta 900 px, por lo que
  ofrece una vista inicial liviana pero no el mismo nivel de detalle al acercar.
- GeoRisk prefiere un derivado COG verificado y mantiene original como fallback.
  Su auditoría documenta que el primer acceso a un objeto remoto puede
  materializar el TIFF completo, que su caché de PNG no tiene cuota/expiración,
  y que un bloqueo compartido serializa los fallos de caché simultáneos. Esos
  detalles se deben corregir antes de adoptar esa arquitectura en GeoCrop.
- La interfaz raster de GeoCrop conserva el preview ligero inicial y ofrece
  «Ver alta resolución» por capa. Al activarlo, Leaflet solicita teselas XYZ de
  256 × 256; cada solicitud lleva Bearer en el encabezado y vuelve a comprobar
  acceso al proyecto. No se entrega la ruta del archivo ni se envía el token en
  la URL. El endpoint acepta GeoTIFF y VRT de mosaicos.
- Rasterio reproyecta mediante `WarpedVRT` y lee solo la ventana de la tesela,
  evitando cargar el TIFF completo en el navegador o por cada solicitud. El
  preview sigue debajo de las teselas como fallback visual. Al mover el mapa o
  desactivar alta resolución se abortan las solicitudes pendientes y se
  liberan las URL de blobs. La tesela de detalle empieza en el zoom calculado
  a partir de la resolución del raster, evitando renderizar tiles de baja
  escala donde el preview de 900 px ya ofrece más detalle; se limita el zoom
  máximo a 20, acorde con el servidor.
- El contraste se calcula con percentiles 2–98 sobre una muestra de hasta
  1.024 × 1.024 píxeles por canal y se reutiliza por checksum, bandas y
  versión del archivo. El primer tile frío puede tardar más por esa muestra;
  los siguientes reutilizan el perfil. Bloqueos por grupo de claves permiten
  calcular perfiles de distintas capas en paralelo. El servicio limita a
  cuatro renders concurrentes por proceso API y usa caché derivada con máximo
  predeterminado de 2 GiB, configurado mediante
  `GEOCROPAI_RASTER_TILE_CACHE_BYTES`. Una limpieza asíncrona revisa la cuota
  cada 500 tiles nuevos y, si se supera, elimina archivos de caché más antiguos
  hasta dejarla en 85 %. El límite cubre también los perfiles sidecar. Las
  respuestas se cachean como privadas durante cinco minutos.
- La teselación se probó con GeoTIFF sintético de 256 × 256, incluyendo
  autenticación/scope de ruta, bandas, coordenadas, salida RGBA y caché. Falta
  medir tiles fríos y calientes con el TIFF real de 1,5 GiB en el navegador del
  usuario; tampoco se convierte el origen a COG en esta primera versión. Así
  se evita introducir conversión larga y almacenamiento duplicado antes de
  demostrar que el acceso por ventanas resuelve el cuello de botella.
- Verificación enfocada final: 38 pruebas de teselas raster, viewport vectorial
  y autorización pasaron; `tsc -b && vite build` terminó correctamente. La
  API local respondió `healthy` y no había jobs activos antes de reconstruir
  los contenedores. La verificación visual con el navegador del usuario sigue
  pendiente porque Chromium no está instalado en este entorno.

## Revisión de la regresión del mapa — 2026-11-25

- La versión anterior limitaba los datos del servidor, pero seguía permitiendo
  hasta 6.000 geometrías y 4 MiB para una única capa; además, cada vector usaba
  un pane propio. Con `preferCanvas`, el coste de memoria del mapa podía crecer
  con la cantidad de panes/canvas visibles. No se obtuvo una traza de Chromium
  para probar que esta fuera la única causa del cierre reportado.
- Los vectores contiguos en el orden de capas ahora comparten pane y canvas.
  Los grupos se separan cuando entre ellos hay otra capa, por lo que el orden
  vector/raster escogido por el usuario se conserva. Las capas raster mantienen
  sus panes independientes.
- Se redujo el límite de viewport a 2.000 geometrías y 2 MiB por capa, y el
  máximo conjunto a 4.000 geometrías y 4 MiB. La vista espacial se usa desde
  3.000 geometrías o 4 MiB de fuente. Para reducir listeners y trabajo por
  entidad, el hover y la selección individual se habilitan hasta 1.000
  geometrías cargadas; al acercar el mapa se recupera la interacción.
- Los cambios del catálogo de capas ya no reinician automáticamente las
  consultas del viewport. Esto evita descargas y parseos repetidos cuando
  cambian metadatos no relacionados con la extensión visible.
- La limpieza de caché de teselas raster restablece su contador bajo el mismo
  bloqueo que registra escrituras, evitando perder la cuenta si se genera una
  tesela durante la limpieza.
- En el proyecto 17, los índices existentes no eran válidos para las rutas y
  firmas de fuente actuales. Se regeneraron los ocho índices vectoriales que
  superan el umbral visual. La capa de 334.803 entidades tardó 44,1 s en
  indexarse; las otras siete tomaron entre 0,59 y 9,53 s cada una. La caché
  ocupa almacenamiento derivado y no altera los GeoJSON fuente.
- Con el índice actualizado, una consulta de toda la extensión de esa capa
  devolvió 2.000 entidades parciales en 1,004 s y 892.760 bytes serializados.
  Es una medida de API/indexación; no incluye transferencia por red ni el
  pintado de Leaflet.
- Verificación local del ajuste: 39 pruebas enfocadas pasaron y el build
  TypeScript/Vite terminó correctamente. El bundle JavaScript es 509,62 kB
  (150,47 kB gzip), todavía sobre el umbral de aviso de Vite. La prueba visual
  de fluidez y estabilidad queda pendiente en el navegador del usuario; no se
  debe declarar resuelto el cierre hasta verificarlo allí.

## Corrección de cobertura parcial de polígonos — 2026-11-26

- La capa `Polígonos por especie · f6cb599f` se veía concentrada en un sector
  porque el límite de 2.000 entidades conservaba los primeros FID del archivo,
  que están agrupados espacialmente. El cliente interpretaba el recorte como si
  la carga se hubiera detenido.
- Para respuestas grandes, la consulta usa el R-tree GeoPackage y distribuye
  una cuota determinista entre una cuadrícula de 12 × 12 sobre la extensión
  visible. Las solicitudes pequeñas mantienen el orden FID para preservar su
  comportamiento. Los datos, etiquetas y geometrías fuente no se modifican.
- Benchmark con la capa real de 334.803 polígonos y su extensión completa:
  tres consultas devolvieron 2.000 entidades parciales y 953.160 bytes cada
  una; mediana 1,069 s. La extensión de las geometrías dibujadas fue
  `(-71,0911, -34,3104, -70,9023, -34,1728)`, cercana a la extensión completa
  `(-71,0933, -34,3106, -70,9019, -34,1721)`. La consulta marca correctamente
  que el resultado es parcial. Esta medición no incluye red ni renderizado del
  navegador.
- Verificación enfocada en el contenedor API: 31 pruebas de viewport y
  autorización pasaron. No se pudo realizar una captura visual en Chromium en
  este entorno; falta confirmar el resultado en el navegador del usuario.

## Cobertura completa y detalle vectorial — 2026-11-26

- La vista de una capa vectorial grande ahora combina un resumen rasterizado
  transparente de toda la extensión con el GeoJSON acotado de la ventana
  visible. Así se conserva la distribución completa al alejar el mapa sin
  enviar cientos de miles de entidades al navegador; los vectores visibles
  mantienen selección e inspección detallada.
- El resumen se genera fuera del worker HTTP y se guarda en caché derivada,
  separado de los datos fuente. La clave de caché considera la fuente, la capa,
  el filtro y el color; los filtros de etiquetas también se aplican a la
  cobertura completa. El tamaño se limita a 4 millones de píxeles y el caché a
  1 GiB por defecto, configurable con
  `GEOCROPAI_VECTOR_OVERVIEW_CACHE_BYTES`.
- Al activar una capa el mapa encuadra su extensión. «Ajustar vista» encuadra
  las capas activas y el detalle vectorial se vuelve a consultar al mover o
  acercar el mapa. La generación inicial del resumen puede ser asíncrona; el
  GeoJSON de detalle permanece disponible mientras se prepara.
- Verificación de esta entrega: build web y compilación Python correctos;
  renderizado sintético de una capa con cobertura completa; API y web
  saludables tras reconstruir Docker; la ruta autenticada
  `/api/v1/layers/{layer_id}/overview.png` aparece en OpenAPI. La interfaz
  volvió a cargar y mostró la vista completa al encuadrar el área. Falta medir
  tiempos, transferencia y memoria con 1, 9 y 25 capas reales activas.

## Próximas mejoras, ordenadas por impacto probable

| Prioridad | Área | Intervención | Medición y condición de aceptación |
| --- | --- | --- | --- |
| 1 | Vectoriales | La cobertura general rasterizada y el detalle GeoJSON por ventana ya están implementados. Evaluar teselas vectoriales (MVT) solo si las mediciones con varias capas muestran que el resumen raster cacheado no basta. | Comparar transferencia, tiempo de primera pintura, pan/zoom y memoria con 1, 9 y 25 capas. Verificar paridad de etiquetas y geometrías en detalle. |
| 2 | TIFF | Primera versión XYZ autenticada y acotada implementada para GeoTIFF/VRT. Evaluar COG interno solo si la medición real muestra que el acceso por ventanas necesita optimización adicional. | Medir primera tesela fría/caliente, memoria y latencia con TIFF de 1,5 GiB; no leer el raster entero en cada petición. |
| 3 | Predicción | Medir lectura, inferencia, vectorización, previews y registro por separado. Publicar raster primero y generar polígonos de forma diferida/cancelable si la vectorización domina. | Reducir tiempo hasta primer resultado sin cambiar los píxeles; validar equivalencia espacial. |
| 4 | TESSERA | Sustituir el índice de coordenadas y solapamientos en RAM por SQLite temporal o clasificación externa con las mismas reglas de redondeo y deduplicación. | Medir RSS y tiempo con el dataset de referencia; comparar conteos y CSV final por checksum lógico. |
| 5 | Jobs | Ejecutar entrenamientos y predicciones en workers durables, independientes del proceso HTTP, con cuotas de CPU/RAM y recuperación tras reinicio. | Cancelación efectiva, ausencia de jobs eternamente `running` y mismo resultado científico. |

La auditoría previa está en `docs/quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md`. Sus observaciones sobre el tramo final de la predicción y el coste de GeoJSON siguen vigentes.

## Corrección de cobertura y clases vectoriales — 2026-11-26

- Al superar el presupuesto de geometrías de una ventana, la interfaz reemplazaba
  la capa vectorial por el raster de la predicción asociada. Ese raster puede
  representar solo los píxeles clasificados y no todos los polígonos de la capa;
  por eso el usuario veía menos cobertura al alejarse. Ahora el detalle GeoJSON
  se omite en esa ventana, pero se mantiene el resumen rasterizado de la propia
  capa vectorial sobre toda su extensión.
- Para vectores multiclase, el resumen completo dibuja cada entidad según su
  `class_id` y usa la misma paleta que la leyenda y el detalle cercano. Los
  filtros aplicados se respetan en el resumen. La versión del renderizador forma
  parte de la clave de caché para evitar reutilizar imágenes generadas por una
  versión anterior.
- La extensión del resumen proviene del índice espacial del servidor. La
  solicitud ya no depende de que el cliente tenga límites de capa en metadatos;
  si faltan, usa los límites WGS84 devueltos por la API.
- El resumen de escala lejana sigue siendo una imagen rasterizada acotada a
  4 millones de píxeles. Mantiene cobertura y distribución de clases, pero las
  entidades de menos de un píxel pueden agregarse visualmente; al acercar, el
  GeoJSON por ventana devuelve geometrías para inspección y selección.
- Verificación de esta corrección: `py_compile` y build TypeScript/Vite
  correctos. No había trabajos activos antes de reiniciar la API; las imágenes
  API/web se reconstruyeron y `/health` respondió `healthy`. El navegador
  recuperó el proyecto con 9 capas y 4 activas. La capa de 46.906 geometrías se
  comprobó a su extensión y con un nivel adicional de zoom alejado: el resumen
  mantuvo la cobertura completa y las 17 clases mientras el detalle visible
  cambió de 858 a 322 geometrías. La imagen real generada mide 1.980 × 2.020
  píxeles, pesa 555 kB y contiene transparencia fuera de las geometrías, 17
  colores de clase y el color de contorno. La página permaneció funcional.
- El inspector consulta el vector seleccionado aunque esté oculto en el mapa;
  así el usuario puede preparar filtros sin activar una capa costosa. Para
  vectores multiclase, sus controles incorporan las etiquetas completas de los
  metadatos y no dependen de que la muestra de la ventana contenga cada clase.
  La vista del usuario confirmó que la capa pudo filtrarse y que el mapa siguió
  utilizable tras los ajustes.
