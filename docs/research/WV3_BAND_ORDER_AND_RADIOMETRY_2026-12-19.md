# WV-3: orden de bandas y radiometría

Fecha: 2026-12-19. Producto inspeccionado: `200015043821_01_P001`.

## Orden espectral

El `.IMD` declara `WV03`, `bandId=Multi-8`, `productLevel=LV2A`, 16 bits,
`radiometricLevel=Corrected` y `panSharpenAlgorithm=UNB`. El GeoTIFF tiene
8 canales `uint16`; su etiqueta `bandList=[6,2,3,7,4,8,5,9]` no es la
correspondencia de esos ocho planos con los nombres espectrales. El código
anterior la interpretaba como orden y generaba Rojo=1, Verde=5, Azul=3,
NIR1=6; por eso la composición RGB no correspondía a la vista natural.

El orden estándar de un producto WV-3 Multi-8 es: 1 Coastal, 2 Blue,
3 Green, 4 Yellow, 5 Red, 6 Red Edge, 7 NIR1, 8 NIR2. Se verifica en la
[documentación de entrega de Polar Geospatial Center](https://www.pgc.umn.edu/guides/delivery-docs/pgc-commercial-satellite-imagery-documentation/).
Para el TIFF inspeccionado el mapeo es **Rojo=5, Verde=3, Azul=2, NIR1=7**;
SWIR queda vacío porque esta escena es VNIR Multi-8. El `bandList` queda
guardado como dato de procedencia y se usa para reconocer el layout, no para
reordenar canales.

El módulo ahora asigna ese orden al importar un sidecar coincidente. También
corrige en pantalla dos mapeos antiguos conocidos si la ficha guardada conserva
el rastro de importación anterior; la base no se cambia en segundo plano. Al
abrir el módulo se muestra el mapeo corregido y se debe pulsar «Guardar ficha y
bandas» para persistirlo. La corrección afecta al módulo de investigación, no
al flujo operacional.

## Qué significa que falta radiometría

DN (*digital number*) es el conteo entero guardado por píxel. Sirve para
representar la imagen y comparar píxeles dentro de una escena bajo cautela,
pero no es por sí mismo radiancia física ni reflectancia comparable entre
sensores. `radiometricLevel=Corrected` del `.IMD` describe una etapa de
corrección relativa; no convierte el valor almacenado a radiancia.

Este `.IMD` sí incluye `absCalFactor`, `effectiveBandwidth` y TDI por banda.
La guía de Maxar da la conversión a radiancia como
`L = GAIN × DN × (absCalFactor / effectiveBandwidth) + OFFSET`. Los valores
GAIN/OFFSET publicados en la nota técnica abierta corresponden a la versión
2015v2; la misma nota dice que se revisan anualmente. No se aplican a una
captura de 2026 sin confirmar la versión válida para este producto. Aun con
radiancia, la reflectancia TOA necesita irradiancia solar, distancia
Tierra-Sol y geometría solar; TOA todavía no corrige atmósfera, topografía ni
BRDF.

Además, este TIFF usa pan-sharpening `UNB`. Maxar advierte que pan-sharpening,
DRA y mosaicos con balance radiométrico pueden transformar DN de forma no
lineal, por lo que hay que tener cautela al aplicar las ecuaciones de
calibración a esos productos. Conservar esta escena para visualizar, dibujar y
hacer extracción **exploratoria**; no presentar sus valores como firma física
calibrada ni como demostración final de separabilidad. Para esa etapa, conseguir
el producto VNIR multispectral original sin pan-sharpen, la tabla de calibración
vigente y confirmar que su preparación es radiométricamente compatible.

Referencias primarias:

- [Maxar, Radiometric Use of WorldView-3 Imagery](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf)
- [Polar Geospatial Center, Commercial Satellite Imagery Documentation](https://www.pgc.umn.edu/guides/delivery-docs/pgc-commercial-satellite-imagery-documentation/)
