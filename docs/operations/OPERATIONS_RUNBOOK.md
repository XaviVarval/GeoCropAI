# Runbook de operación y actualización

**Versión:** 1.0 · **Fecha:** 2026-11-20 · **Entorno descrito:** Docker Compose local.

## Requisitos previos

- Docker Engine/Desktop y plugin Docker Compose.
- Espacio para Postgres, `app_data`, modelos, archivos temporales y outputs.
- `secrets/` solo si se usa una credencial GEE de servicio; OAuth personal se
  configura desde Studio.
- `.env` privado con password de Postgres, `API_KEY` aleatoria y configuración
  opcional GEE. No subirlo a Git ni adjuntarlo a reportes.

Genera dos secretos distintos con:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(48))'
```

Copia un valor nuevo para `API_KEY`; para `POSTGRES_PASSWORD`, conserva primero
la credencial que corresponde al rol del volumen existente. Cambiar solo la
variable del contenedor no cambia la contraseña guardada por PostgreSQL.

## Puesta en marcha

```bash
cp .env.example .env   # solo si aún no existe; nunca sobrescribas tu .env
${EDITOR:-nano} .env
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

Si la base ya tiene un volumen persistente, no apliques cambios de password a
ciegas. Confirma primero acceso al rol y backup; rota la credencial en la base
con un procedimiento controlado y sincroniza `.env`. Conserva `pgdata`,
`app_data`, `app_models` y `mlflow_data`.

## Exposición de puertos

Por defecto, web, API y dashboard se enlazan a `127.0.0.1`. API y Streamlit
permanecen en loopback; el puerto del dashboard no sigue la configuración
externa porque Streamlit no tiene login propio y recibe la API key. Si se
publica la web, configura `GEOCROPAI_WEB_BIND_ADDRESS` solo para que la alcance
un proxy TLS autenticado; no expongas directamente su HTTP. No publiques
Postgres o MLflow en interfaces externas. Configura `GEOCROPAI_WEB_ORIGIN` y el
redirect OAuth exactos para el hostname HTTPS.

## Comprobación y logs

```bash
docker compose ps
docker compose logs --tail=200 api web db dashboard mlflow model-importer
```

Comprueba la web, `GET /health`, el healthcheck de Postgres y que Studio cargue
el proyecto esperado. Revisa que un job interrumpido haya cambiado a estado
terminal; las predicciones y entrenamientos locales no se reanudan tras reinicio.
Las exportaciones que ya están en Earth Engine se reconcilian con el servicio.

## Actualización segura

1. Evita iniciar una actualización mientras haya una predicción/entrenamiento
   local que el usuario necesite conservar; registra IDs/estados.
2. Haz backup coherente de Postgres y de `app_data` (incluida la llave de
   cifrado OAuth); protege las copias con cifrado y control de acceso.
3. Confirma credenciales del volumen existente. Resuelve `API_KEY` y
   `POSTGRES_PASSWORD` antes de ejecutar Compose.
4. Reconstruye y recrea servicios: `docker compose up -d --build`.
5. Verifica healthchecks, logs y login. Reautoriza Google solo si se cambió o
   perdió la clave OAuth persistente.
6. Conserva el backup hasta confirmar el uso normal.

**Nunca uses `docker compose down -v` para actualizar:** elimina volúmenes con
la base, los archivos y las llaves cifradas.

## Recuperación y seguridad

- Un cambio de `POSTGRES_PASSWORD` en `.env` no modifica el rol dentro de un
  volumen existente; coordina ambos lados.
- Rotar `API_KEY` requiere actualizar API y dashboard juntos.
- Perder `app_data/gee_oauth_token.key` invalida la capacidad de descifrar
  credenciales OAuth almacenadas; recupera la llave desde backup protegido o
  pide reconectar a cada usuario.
- Si una credencial se expone, revócala en Google/Cloud y reemplázala; no la
  copies en logs, tickets ni documentación.
- Para restaurar, detén escritores, restaura backup compatible de Postgres y
  volúmenes, y verifica integridad antes de habilitar usuarios.

## Límites de trabajo

Las tareas GEE remotas pertenecen a Earth Engine y pueden reconciliarse. Los
entrenamientos y predicciones corren dentro del API; reiniciar el contenedor
interrumpe el cálculo y el startup lo registra como `failed` o `cancelled`.
La ejecución durable con reintento requiere un worker/cola persistente y queda
fuera del despliegue Compose actual.
