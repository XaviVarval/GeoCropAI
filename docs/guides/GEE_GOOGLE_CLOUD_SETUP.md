# Conectar Google Earth Engine y Google Cloud a GeoCrop Studio

Actualizado: 2026-11-15

Esta guía refleja el flujo implementado. Cada usuario puede usar su propia
cuenta Google, su proyecto Earth Engine y su cliente OAuth. El administrador no
necesita cargar el JSON de cada usuario.

## Las tres piezas

| Pieza | Para qué sirve |
| --- | --- |
| Cuenta Google del usuario | Autoriza Earth Engine y determina la identidad cuyo Drive recibe exportaciones. También debe tener acceso a los Assets privados consultados. |
| Proyecto Google Cloud registrado para Earth Engine | Ejecuta las solicitudes y aplica permisos y cuotas. Se selecciona en GeoCrop. |
| Cliente OAuth tipo Aplicación web | Identifica la aplicación que pide autorización. El JSON contiene client ID, client secret y URI de retorno; no es contraseña Gmail ni cuenta de servicio. |

Conviene usar un proyecto Cloud propio y registrarlo para Earth Engine. En la
práctica, usar el mismo proyecto para el cliente OAuth y para Earth Engine
simplifica permisos y administración; cumplen funciones distintas.

## 1. Confirma la URL de GeoCrop

En desarrollo local, la URI configurada actualmente es exactamente:

    http://localhost:3000/

Incluye protocolo y barra final. El backend usa GEE_OAUTH_REDIRECT_URI; el valor
inicial aparece en docker-compose.yml y .env.example. En producción debe usarse
la URL HTTPS pública del sistema y configurar ese valor en el backend.
GEOCROPAI_WEB_ORIGIN es el origen de la interfaz para CORS; no sustituye la URI
de retorno OAuth.

La URI mostrada por GeoCrop es la referencia para esa instalación. Si cambia el
dominio o la ruta, cada cliente OAuth debe registrar la nueva URI y el usuario
debe cargar nuevamente su JSON y autorizar la cuenta.

## 2. Prepara Earth Engine

1. En Google Cloud Console crea o selecciona un proyecto que pertenezca a la
   cuenta/organización que lo administrará.
2. Registra el proyecto para uso comercial o no comercial de Earth Engine,
   según corresponda. Confirma que Earth Engine API esté habilitada.
3. Asegura que la cuenta que conectarás tenga permiso para usar el proyecto y
   acceder a los Assets privados requeridos.
4. Copia el ID del proyecto Cloud y escríbelo en el campo de proyecto GEE de
   GeoCrop; no uses el nombre visible del proyecto.

Plan, cuotas y elegibilidad dependen de Google y del proyecto de cada usuario.
GeoCrop no transfiere cuotas entre cuentas.

## 3. Configura el consentimiento OAuth

En Google Cloud Console abre Google Auth Platform:

1. Completa Branding con el nombre de la app y un correo de contacto.
2. Una cuenta Gmail personal normalmente requiere Audience tipo External.
3. Si el estado es Testing, agrega como test user cada cuenta que autorizará la
   aplicación, incluido el Gmail del usuario.
4. En Data Access revisa los alcances que pide GeoCrop: identidad (openid,
   email), Earth Engine y Drive.

Esto resuelve el acceso denegado por una aplicación en pruebas cuando la cuenta
no está incluida como test user. Google limita a 100 los test users de una app
en Testing y sus autorizaciones caducan a los siete días. Para uso continuo,
revisa el estado de publicación y los requisitos de verificación de Google para
los alcances solicitados. Cambiar a Production no elimina por sí solo esos
requisitos. **External no significa que la app sea pública:** mientras esté en
Testing solo acceden los test users. No hace falta publicarla para probarla con
tu propia cuenta.

## 4. Crea y descarga el cliente

En Google Auth Platform → Clients:

1. Crea un cliente OAuth de tipo **Web application**.
2. En **Authorized redirect URIs**, agrega exactamente la URI del paso 1. En
   desarrollo local: `http://localhost:3000/`.
3. Guarda el cliente y descarga el JSON.
4. Comprueba que incluya el objeto `web`, `client_id`, `client_secret` y una
   lista `redirect_uris` con esa URI exacta.

GeoCrop valida el tipo Web y la coincidencia literal de la URI. No cargues aquí
un JSON de cuenta de servicio ni un cliente OAuth Desktop. Si Google muestra
`redirect_uri_mismatch`, compara protocolo, dominio, puerto, ruta y barra final.

## 5. Carga el cliente y conecta la cuenta

1. Inicia sesión en GeoCrop y abre el proyecto de trabajo.
2. Si GeoCrop ofrece un cliente OAuth del sistema, puedes pulsar **Conectar
   Google y Drive** sin crear ni subir un JSON. Si usarás tu propio cliente,
   abre Configuración de Google OAuth y carga ahí el JSON Web descargado.
3. Ingresa el ID del proyecto Cloud registrado para Earth Engine.
4. Pulsa **Conectar Google y Drive** y elige el Gmail agregado como test user.
5. Acepta los permisos y regresa a GeoCrop. Confirma que el panel muestre la
   cuenta y el proyecto conectados.
6. En **Detección → Importar imagen desde GEE**, selecciona el año de la
   temporada y una preferencia de salida: **Automática** (GEE decide si genera
   un TIFF o teselas) o **Intentar un solo GeoTIFF** (solicita un COG único,
   sujeto a los límites de Earth Engine). GeoCrop crea la tarea
   `Export.image.toDrive` en la carpeta `EarthEngine` del Drive de esa cuenta.

El JSON se procesa en el servidor; el secreto OAuth y el refresh token se
guardan cifrados asociados al usuario/proyecto. No pegues su contenido en
chats, tickets ni documentación. El administrador solo configura un cliente
compartido si deliberadamente ofrece una credencial de plataforma por defecto.

La cuenta de servicio JSON es una opción avanzada separada para ciertas
consultas de Assets o CSV. No representa el Drive personal y no reemplaza el
cliente OAuth Web de este flujo.

## 6. Comprueba la conexión

- El estado de GEE debe mostrar la cuenta y el proyecto conectados.
- Confirma que esa cuenta tiene acceso al Asset o la capa de origen.
- Prueba con una exportación pequeña antes de solicitar un área extensa.
- Revisa el estado de la tarea en GeoCrop/Tasks de Earth Engine. Al terminar,
  busca el resultado en `EarthEngine` del Drive autorizado.

El composite anual de cerezo mantiene las 50 bandas actuales y ambas
preferencias exportan ese mismo composite. Earth Engine no crea un ZIP. Si la
tarea entrega varias teselas, descarga todas las piezas de la misma tarea y
comprímelas juntas; luego súbelas con **Subir mosaico GeoTIFF (ZIP)**. Si entrega
un TIFF, súbelo con **Subir TIFF**. GeoCrop no descarga el archivo desde Drive
automáticamente. Consulta el detalle de límites y compatibilidad en
[gee-drive-export.md](../architecture/gee-drive-export.md).

## Diagnóstico rápido

| Síntoma | Revisión |
| --- | --- |
| `access_denied` o app no verificada durante Testing | Añade el Gmail como test user en Audience y comprueba que se eligió esa cuenta. En Testing puede ser necesaria una autorización nueva cada siete días. |
| `redirect_uri_mismatch` | Compara la URI configurada en el backend con Authorized redirect URIs, incluidos protocolo, puerto y barra final. |
| Earth Engine API deshabilitada/proyecto no registrado | Selecciona el Cloud project correcto, completa el registro y habilita Earth Engine API. |
| Asset inexistente o acceso denegado | Revisa el ID y comparte el Asset con la cuenta Google conectada. |
| Exportación no aparece en Drive | Confirma estado en GeoCrop/Tasks; el destino es el Drive OAuth conectado y la carpeta se llama `EarthEngine`. En modo de archivo único, un fallo por tamaño o capacidad puede requerir reintentar en Automática. |
| Token revocado o ilegible | Desconecta y autoriza otra vez. En Docker conserva juntos PostgreSQL y el volumen `app_data`, que contiene la llave de cifrado. |

## Referencias oficiales

- [Acceso a Earth Engine: proyectos Cloud, registro y API](https://developers.google.com/earth-engine/guides/access)
- [OAuth 2.0 para aplicaciones web](https://developers.google.com/identity/protocols/oauth2/web-server)
- [Configurar consentimiento OAuth y test users](https://developers.google.com/workspace/guides/configure-oauth-consent)
- [Audiencia y expiración de test users](https://support.google.com/cloud/answer/15549945?hl=es)
- [Requisitos de verificación OAuth](https://support.google.com/cloud/answer/13461325?hl=es)
- [Export.image.toDrive](https://developers.google.com/earth-engine/apidocs/export-image-todrive)
