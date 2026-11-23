# Matriz de alineación con normas y buenas prácticas

**Versión:** 1.0 · **Fecha de revisión:** 2026-11-20

Esta matriz organiza el desarrollo y la evidencia documental de GeoCropAI.
Describe una **alineación de ingeniería**; no declara conformidad certificada,
auditoría acreditada ni certificación ISO.

## Referencias aplicables

| Referencia vigente | Aplicación en GeoCropAI | Evidencia local |
| --- | --- | --- |
| [ISO/IEC/IEEE 12207:2026](https://www.iso.org/standard/90219.html) — procesos del ciclo de vida de software | Requisitos, diseño, implementación, verificación, operación, mantenimiento y retirada. | `requirements/SYSTEM_REQUIREMENTS.md`, arquitectura, changelog, runbook, auditoría y legacy. |
| [ISO/IEC/IEEE 15289:2019](https://www.iso.org/standard/74909.html) — contenido de información del ciclo de vida | Estructura documental, identificación, estado, audiencia y trazabilidad. | `docs/README.md`, requisitos, arquitectura, decisiones y matrices. |
| [ISO/IEC 25010:2023](https://www.iso.org/standard/78176.html) — modelo de calidad de producto | Seguridad, fiabilidad, eficiencia de desempeño, mantenibilidad, compatibilidad y adecuación funcional. | Auditorías de seguridad/calidad, criterios NFR y evidencia de verificación. |
| [ISO/IEC 27001:2022 + Amd 1:2024](https://www.iso.org/standard/27001) y [ISO/IEC 27002:2022](https://www.iso.org/standard/75652.html) | Gestión y controles de seguridad para secretos, identidades, almacenamiento, respaldos y operación. | Auditoría de seguridad, `.env.example`, Compose y runbook. No hay SGSI/certificación declarado. |
| [ISO/IEC 27034-1:2011](https://www.iso.org/standard/44378.html) — seguridad de aplicaciones | Integrar requisitos y controles de seguridad a lo largo del ciclo de desarrollo. | Revisión de autenticación, uploads, autorización, dependencias y controles de despliegue. |
| [NIST SP 800-218 SSDF v1.1](https://csrc.nist.gov/pubs/sp/800/218/final) | Prácticas de desarrollo seguro: proteger, preparar, producir software bien asegurado y responder vulnerabilidades. | Skills ECC aplicadas, revisión, gestión de dependencias, CI/release pendientes de fortalecer. |
| [OWASP ASVS 5.0.0](https://asvs.owasp.org/) y [OWASP Top 10:2025](https://top10.owasp.org/2025/0x00_2025-Introduction/) | Verificación de controles web/API y clasificación de riesgos. | Auditoría de seguridad; falta ejecutar checklist ASVS completo y pentest externo. |

## Trazabilidad del sistema

| Tema | Requisito/control | Implementación/evidencia | Estado |
| --- | --- | --- | --- |
| Identidad | NFR-01: solo sesiones válidas acceden a Studio. | `src/api/studio_auth.py`; login/registro en `src/api/routes/studio.py`. | Implementado; suite y revisión externa de sesión pendientes. |
| Autorización | FR-01: aislamiento por proyecto. | Helpers de membresía y propiedad en Studio. | Revisado en código; requiere prueba multiusuario en entorno real. |
| Secretos | NFR-02: no usar fallbacks conocidos. | Variables Compose obligatorias; `.env` privado con API key nueva y contraseña PostgreSQL existente validada sin rotación. | Desplegado; `.env` con permisos 0600 y sin valores expuestos en logs. |
| Upload | NFR-04/NFR-05: límites, validación y extracción segura. | ASGI middleware, rutas por streaming, `src/data/raster_mosaic.py`. | Código revisado; carga >200 MB pendiente. |
| OAuth/GEE | FR-10: credenciales ligadas a persona/proyecto. | PKCE, state de un uso, cifrado local de tokens y checks de ownership. | Revisado en código; prueba real con GEE pendiente. |
| Importación ML | NFR-01: reducir riesgo de deserialización. | `model-importer` aislado; `pickle.load` corre en hijo UID/GID 1001. | Aislamiento del contenedor verificado dinámicamente; muestra maliciosa controlada pendiente. |
| Fiabilidad | NFR-03: estados terminales tras reinicio. | Recovery startup para exportaciones, entrenamiento y predicción local. | Corregido en checkout; proceso aún no durable. |
| Rendimiento | NFR-04: evitar bloqueo de event loop y memoria excesiva. | Rutas de lectura síncrona en threadpool; raster por ventanas; upload por streaming. | Parcial; el subagente tiene una mejora de uploads en revisión. |
| Calidad científica | FR-05/NFR-06: modelo y datos reproducibles. | Esquemas de bandas, reportes, `polygon_id`, evaluación espacial independiente. | Funcional; validación de generalización depende de referencia independiente. |
| Operación | NFR-08/NFR-09: despliegue observable y con exposición explícita. | Healthchecks, logs, puertos loopback y runbook. | Desplegado y healthchecks verificados; servicios externos requieren proxy TLS autenticado. |

## Ciclo de cambio recomendado

1. Registrar necesidad y criterio de aceptación en un issue/plan versionado.
2. Consultar Graphify e identificar módulos vigentes y dependencias.
3. Revisar amenazas e impacto científico/operativo antes de modificar.
4. Implementar en cambios pequeños; conservar contratos de datos y rollback.
5. Ejecutar pruebas existentes, escaneo de dependencias y revisión de código.
6. Actualizar requisitos, arquitectura, seguridad, operación y changelog.
7. Desplegar con backup, healthchecks y revisión de trabajos en curso.

## Brechas que requieren trabajo organizacional

- No existe aquí evidencia de política formal de seguridad, inventario de
  activos aprobado, análisis de impacto, gestión de riesgos, ciclo de parches,
  segregación de funciones o auditorías internas; no atribuir estos controles a
  un SGSI.
- No se mantiene todavía una SBOM ni escaneo CVE automático con feed vigente.
- No se ejecutó una evaluación completa ASVS ni pentest.
- La evidencia de cambios es limitada porque este checkout no tiene un
  repositorio Git utilizable. El despliegue local y sus healthchecks sí se
  verificaron el 2026-11-20.
