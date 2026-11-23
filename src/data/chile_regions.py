"""
Listado canónico de las 16 regiones administrativas de Chile.

Usado para poblar selectores de región en el dashboard (y, en el futuro,
para normalizar/validar el campo `region` al persistir parcelas), de modo
que el filtro siempre muestre el listado completo del país aunque todavía
no haya parcelas analizadas en algunas regiones.

Orden: de norte a sur (orden administrativo estándar).
"""

CHILE_REGIONS: list[str] = [
    "Arica y Parinacota",
    "Tarapacá",
    "Antofagasta",
    "Atacama",
    "Coquimbo",
    "Valparaíso",
    "Metropolitana de Santiago",
    "Libertador General Bernardo O'Higgins",
    "Maule",
    "Ñuble",
    "Biobío",
    "La Araucanía",
    "Los Ríos",
    "Los Lagos",
    "Aysén del General Carlos Ibáñez del Campo",
    "Magallanes y de la Antártica Chilena",
]

# Alias cortos/comunes que pueden aparecer en catastros o shapefiles reales,
# mapeados a su nombre oficial canónico.
REGION_ALIASES: dict[str, str] = {
    "arica y parinacota": "Arica y Parinacota",
    "tarapaca": "Tarapacá",
    "tarapacá": "Tarapacá",
    "antofagasta": "Antofagasta",
    "atacama": "Atacama",
    "coquimbo": "Coquimbo",
    "valparaiso": "Valparaíso",
    "valparaíso": "Valparaíso",
    "metropolitana": "Metropolitana de Santiago",
    "region metropolitana": "Metropolitana de Santiago",
    "rm": "Metropolitana de Santiago",
    "o'higgins": "Libertador General Bernardo O'Higgins",
    "ohiggins": "Libertador General Bernardo O'Higgins",
    "libertador bernardo o'higgins": "Libertador General Bernardo O'Higgins",
    "maule": "Maule",
    "nuble": "Ñuble",
    "ñuble": "Ñuble",
    "biobio": "Biobío",
    "biobío": "Biobío",
    "araucania": "La Araucanía",
    "la araucania": "La Araucanía",
    "araucanía": "La Araucanía",
    "la araucanía": "La Araucanía",
    "los rios": "Los Ríos",
    "los ríos": "Los Ríos",
    "los lagos": "Los Lagos",
    "aysen": "Aysén del General Carlos Ibáñez del Campo",
    "aysén": "Aysén del General Carlos Ibáñez del Campo",
    "magallanes": "Magallanes y de la Antártica Chilena",
}


def normalize_region(name: str | None) -> str | None:
    """Normaliza un nombre de región a su forma oficial canónica si se reconoce
    un alias; si no se reconoce, devuelve el valor original sin modificar."""
    if not name:
        return name
    return REGION_ALIASES.get(name.strip().lower(), name)
