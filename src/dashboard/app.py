"""
Dashboard Streamlit para visualización de detección de cerezos.

Incluye:
- Mapa interactivo con parcelas detectadas
- Panel de búsqueda y filtros
- Gráficos de series temporales
- Panel de comparación
- Estadísticas agregadas
"""

import base64
import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import folium
import os
import httpx

# Listado canónico de las 16 regiones de Chile (debe coincidir con
# src/data/chile_regions.py, usado por el backend para normalizar el campo
# `region` al persistir parcelas). Duplicado aquí en vez de importado porque
# el dashboard se mantiene desacoplado de src/api|models — solo habla con
# la API por HTTP.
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
from streamlit_folium import st_folium


def _img_to_b64(path: str) -> str:
    """Convierte imagen a base64 para embeber en HTML."""
    try:
        return base64.b64encode(Path(path).read_bytes()).decode()
    except Exception:
        return ""


# Ruta del logo FACH (relativa al archivo app.py)
_STATIC_DIR = Path(__file__).parent / "static"
_LOGO_FACH_PATH = _STATIC_DIR / "logo_fach.png"
_LOGO_CEN_PATH = _STATIC_DIR / "logocensf.png"


# --- Configuración de la página ---
st.set_page_config(
    page_title="Sistema de Detección de Cerezos · FACH",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.environ.get("API_URL", "http://localhost:8000")
# /upload/* y /modelo/* requieren esta key (ver src/api/auth.py) — inyectada
# vía docker-compose.yml, misma variable que usa el contenedor api.
API_HEADERS = {"X-API-Key": os.environ.get("API_KEY", "")}

# ── Tema activo (claro/oscuro) ───────────────────────────────────────────────
# El estilo institucional se adapta al tema que el usuario elija en
# Settings → Theme. Antes, el tema espacial oscuro se aplicaba SIEMPRE con
# !important, lo que rompía el modo claro (texto claro sobre fondo claro,
# menús desplegables ilegibles). El tema por defecto (oscuro) se define en
# .streamlit/config.toml para que los widgets nativos (dropdowns, tablas)
# sean coherentes con este CSS.
def _detect_theme() -> str:
    """Tema activo de Streamlit: 'dark' | 'light' (fallback: 'dark')."""
    try:
        theme_type = getattr(st.context.theme, "type", None)
        if theme_type in ("light", "dark"):
            return theme_type
    except Exception:
        pass
    return "dark"


_THEME = _detect_theme()
_IS_DARK = _THEME == "dark"

_PLOTLY_TEMPLATE = "plotly_dark" if _IS_DARK else "plotly_white"
_PLOTLY_FONT = "#cdd5f0" if _IS_DARK else "#2b3b58"


def _themed_fig(fig):
    """Aplica el tema activo a una figura Plotly: template acorde al modo,
    fondo transparente (se integra con el fondo de la app en ambos temas) y
    color de fuente legible. Aplicar a TODA figura antes de st.plotly_chart."""
    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=_PLOTLY_FONT),
    )
    return fig


# ── CSS compartido: responsividad (ambos temas) ─────────────────────────────
_CSS_SHARED = """
/* Tipografía institucional: Space Grotesk (titulares, tracking técnico),
   Inter (texto de cuerpo) e IBM Plex Mono (valores/datos numéricos). */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, .stApp, .stApp p, .stApp li,
.stApp span:not([data-testid="stIconMaterial"]),
.stApp div:not([data-testid="stIconMaterial"]),
.stApp label, .stMarkdown, [data-testid="stSidebar"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.st-key-inst_header .titles h2, .st-key-inst_footer .footer-text strong,
.sidebar-inst p b, [data-testid="stSidebar"] h1 {
    font-family: 'Space Grotesk', 'Segoe UI', sans-serif !important;
    letter-spacing: 0.3px;
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', 'Consolas', monospace !important;
    letter-spacing: 0.2px;
}

/* Los íconos nativos de Streamlit (flecha de reabrir sidebar, ayudas "?",
   flechas de expander, etc.) son ligaduras de la fuente Material Symbols:
   el texto literal ("double_arrow_right"...) se dibuja como ícono SOLO si
   esa fuente se aplica. La regla de tipografía de arriba (.stApp span, ...)
   la pisaba al cargar después sin !important. Se reafirma aquí para
   cualquier ícono, sin importar dónde caiga en el DOM. */
[data-testid="stIconMaterial"],
span[data-testid^="stIcon"],
[data-testid="stSidebarCollapsedControl"] span,
[data-testid="stExpanderToggleIcon"] {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
}

/* Cromo nativo de Streamlit: se vuelve transparente el fondo de la barra
   superior (para que no se vea como una franja sólida) sin tocar su altura
   ni ocultar el toolbar completo — ahí vive anclado el botón para
   reabrir el sidebar cuando está colapsado, y ocultarlo por completo
   (display:none) lo desactivaba. "Deploy"/GitHub/menú ya se ocultan de
   forma nativa vía toolbarMode="minimal" en .streamlit/config.toml. */
[data-testid="stHeader"] {
    background: transparent !important;
}
footer { visibility: hidden; }

/* Contenedor principal: tope de ancho en monitores grandes, padding fluido */
.stApp .block-container {
    max-width: 1700px;
    padding-top: clamp(0.6rem, 1.2vw, 1.4rem);
    padding-left: clamp(0.8rem, 3vw, 4rem);
    padding-right: clamp(0.8rem, 3vw, 4rem);
}

/* Tabs: envuelven en varias filas en pantallas angostas (antes desbordaban) */
.stTabs [role="tablist"] { flex-wrap: wrap; row-gap: 2px; }

/* Iframes (mapas Folium / vista 3D) nunca más anchos que su contenedor */
iframe { max-width: 100% !important; }

/* Métricas (KPIs): tipografía fluida, sin desbordes */
[data-testid="stMetric"], [data-testid="metric-container"] {
    border-radius: 8px;
    padding: 8px 10px;
    overflow: hidden;
    min-width: 0;
}
[data-testid="stMetricValue"] {
    font-size: clamp(1.05rem, 0.9vw + 0.75rem, 1.8rem) !important;
    font-weight: 700;
}
[data-testid="stMetricLabel"] {
    font-size: clamp(0.7rem, 0.3vw + 0.62rem, 0.95rem) !important;
    white-space: normal;
}

/* Columnas: en pantallas angostas pasan a 2 por fila en vez de aplastarse
   (los KPIs de 4 columnas quedaban ilegibles en ventanas chicas) */
@media (max-width: 780px) {
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 calc(50% - 0.75rem) !important;
        min-width: calc(50% - 0.75rem) !important;
    }
}

/* Header y footer institucionales: paneles tipo "membrete" que envuelven
   los st.columns() nativos existentes (con key= se targetea el wrapper
   real que genera Streamlit — st-key-<key> — sin reconstruir el layout
   en un div propio, que es lo que causaba problemas de HTML previamente). */
.st-key-inst_header, .st-key-inst_footer {
    border-radius: 8px;
    padding: clamp(10px, 1.5vw, 16px) clamp(14px, 2vw, 28px) !important;
}
.st-key-inst_header { margin-bottom: 20px; }
.st-key-inst_footer { margin-top: 32px; }

.st-key-inst_header .titles .eyebrow {
    display: block;
    font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
    font-size: clamp(0.6rem, 0.25vw + 0.55rem, 0.7rem);
    font-weight: 600;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    margin-bottom: 3px;
}
.st-key-inst_header .titles h2 {
    margin: 0;
    font-weight: 600;
    font-size: clamp(1rem, 1.4vw + 0.6rem, 1.4rem);
    letter-spacing: 0.3px;
}
.st-key-inst_header .titles p {
    margin: 4px 0 0;
    font-size: clamp(0.68rem, 0.4vw + 0.58rem, 0.84rem);
    line-height: 1.45;
}
@media (max-width: 640px) {
    .st-key-inst_header .titles p .detail { display: none; }
}
.st-key-inst_footer .footer-text strong { display: block; font-size: 0.85rem; letter-spacing: 0.4px; margin-bottom: 3px; }
.st-key-inst_footer .footer-text span { display: block; font-size: 0.75rem; margin-top: 2px; }

/* Bloque institucional del sidebar */
.sidebar-inst { text-align: center; padding: 10px 6px 12px; margin-bottom: 10px; }
.sidebar-inst img { height: 58px; width: auto !important; margin: 3px 6px; }
.sidebar-inst p { font-size: 0.7rem; margin: 6px 0 0; line-height: 1.45; }

/* Evita que el atenuado nativo de Streamlit durante un rerun se perciba
   como pantallazo (especialmente notorio sobre el tema oscuro) */
[data-stale="true"] {
    opacity: 0.97 !important;
    transition: opacity 0.15s ease-out !important;
}

/* ── Sidebar: scrollbar funcional y responsive en todas las resoluciones ──
   Streamlit fija el aside con position:fixed y height:100vh; nos aseguramos
   de que el contenedor interior sea scrollable y el scrollbar sea visible. */
[data-testid="stSidebar"] {
    overflow: hidden;
}
[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div:first-child {
    height: 100vh;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    scrollbar-width: thin;
    /* scrollbar-color se define por tema más abajo */
}
/* Webkit (Chrome / Edge / Safari) — track */
[data-testid="stSidebarContent"]::-webkit-scrollbar,
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
    width: 5px;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-track,
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-track {
    background: transparent;
}
"""

# ── CSS modo OSCURO: tema espacial con estrellas animadas ───────────────────
# Las reglas de color van scopeadas a .stApp: los menús desplegables de los
# widgets se renderizan en un portal FUERA de .stApp y deben heredar el tema
# nativo de Streamlit (antes, las reglas globales los dejaban ilegibles).
_CSS_DARK = """
.stApp {
    background: radial-gradient(ellipse at 20% 50%,
        #0d1b3e 0%,
        #0a0f2c 40%,
        #050810 100%) !important;
}

/* Capa de estrellas 1 (pequeñas, rápidas) */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    z-index: 0;
    pointer-events: none;
    background-image:
        radial-gradient(1px 1px at 10% 15%, rgba(255,255,255,0.9), transparent),
        radial-gradient(1px 1px at 25% 5%,  rgba(255,255,255,0.7), transparent),
        radial-gradient(1px 1px at 40% 30%, rgba(255,255,255,0.8), transparent),
        radial-gradient(1px 1px at 55% 8%,  rgba(255,255,255,0.6), transparent),
        radial-gradient(1px 1px at 70% 20%, rgba(255,255,255,0.9), transparent),
        radial-gradient(1px 1px at 85% 12%, rgba(255,255,255,0.7), transparent),
        radial-gradient(1px 1px at 92% 45%, rgba(255,255,255,0.8), transparent),
        radial-gradient(1px 1px at 15% 60%, rgba(255,255,255,0.6), transparent),
        radial-gradient(1px 1px at 30% 75%, rgba(255,255,255,0.9), transparent),
        radial-gradient(1px 1px at 50% 55%, rgba(255,255,255,0.7), transparent),
        radial-gradient(1px 1px at 65% 70%, rgba(255,255,255,0.8), transparent),
        radial-gradient(1px 1px at 80% 80%, rgba(255,255,255,0.6), transparent),
        radial-gradient(1px 1px at 5%  90%, rgba(255,255,255,0.9), transparent),
        radial-gradient(1px 1px at 45% 95%, rgba(255,255,255,0.7), transparent),
        radial-gradient(1px 1px at 75% 92%, rgba(255,255,255,0.8), transparent),
        radial-gradient(1px 1px at 20% 40%, rgba(200,220,255,0.6), transparent),
        radial-gradient(1px 1px at 60% 35%, rgba(200,220,255,0.7), transparent),
        radial-gradient(1px 1px at 90% 65%, rgba(200,220,255,0.5), transparent),
        radial-gradient(1px 1px at 35% 88%, rgba(200,220,255,0.6), transparent),
        radial-gradient(2px 2px at 88% 28%, rgba(255,255,255,0.4), transparent),
        radial-gradient(2px 2px at 3%  50%, rgba(255,255,255,0.4), transparent),
        radial-gradient(2px 2px at 58% 78%, rgba(255,255,255,0.4), transparent);
    animation: twinkle 8s ease-in-out infinite alternate;
}

/* Capa de estrellas 2 (medianas, lentas) */
.stApp::after {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    z-index: 0;
    pointer-events: none;
    background-image:
        radial-gradient(2px 2px at 8%  22%, rgba(255,255,200,0.6), transparent),
        radial-gradient(2px 2px at 33% 18%, rgba(255,255,200,0.5), transparent),
        radial-gradient(2px 2px at 62% 10%, rgba(255,220,150,0.6), transparent),
        radial-gradient(2px 2px at 78% 35%, rgba(255,255,200,0.5), transparent),
        radial-gradient(2px 2px at 95% 55%, rgba(255,255,200,0.6), transparent),
        radial-gradient(2px 2px at 18% 72%, rgba(255,255,200,0.5), transparent),
        radial-gradient(2px 2px at 48% 68%, rgba(255,220,150,0.6), transparent),
        radial-gradient(2px 2px at 72% 82%, rgba(255,255,200,0.5), transparent),
        radial-gradient(3px 3px at 22% 85%, rgba(255,255,255,0.3), transparent),
        radial-gradient(3px 3px at 55% 42%, rgba(255,255,255,0.3), transparent),
        radial-gradient(3px 3px at 83% 15%, rgba(255,255,255,0.3), transparent);
    animation: twinkle 12s ease-in-out infinite alternate-reverse;
}

@keyframes twinkle {
    0%   { opacity: 0.35; }
    50%  { opacity: 0.85; }
    100% { opacity: 0.45; }
}

.stApp > * {
    position: relative;
    z-index: 1;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,
        rgba(11,17,42,0.98) 0%,
        rgba(6,10,28,0.98) 100%) !important;
    border-right: 1px solid rgba(140,155,190,0.16);
}
[data-testid="stSidebar"] * { color: #e4e7f2 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stCheckbox label { color: #9aa8c4 !important; }

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    color: #e4e7f2 !important;
}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div { color: #c3cbe0; }

[data-testid="stMetric"], [data-testid="metric-container"] {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(150,165,200,0.18);
    border-left: 2px solid rgba(201,162,39,0.55);
}
[data-testid="stMetricValue"] { color: #9db8dd !important; }
[data-testid="stMetricLabel"] {
    color: #8b98b8 !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    font-size: 0.72rem !important;
}

.stTabs [role="tab"] { color: #8b98b8 !important; }
.stTabs [aria-selected="true"] {
    color: #dcc478 !important;
    border-bottom-color: #c9a227 !important;
}

[data-testid="stDataFrame"] { background: rgba(9,13,32,0.75) !important; }

[data-testid="stExpander"] {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(150,165,200,0.14);
    border-radius: 6px;
}

[data-testid="stAlert"] {
    background: rgba(14,20,44,0.7) !important;
    border: 1px solid rgba(150,165,200,0.2);
}

hr { border-color: rgba(150,165,200,0.18) !important; }

/* Header institucional: panel plano tipo "membrete" — sin degradé arcoíris
   ni resplandor; el acento dorado (insignia FACH) marca la jerarquía. */
.st-key-inst_header {
    background: rgba(9,14,34,0.92) !important;
    border: 1px solid rgba(150,165,200,0.2) !important;
    border-top: 2px solid #c9a227 !important;
}
.st-key-inst_header .titles .eyebrow { color: #b89530 !important; }
.st-key-inst_header .titles h2 { color: #e4e7f2 !important; }
.st-key-inst_header .titles p { color: #8b98b8 !important; }

.st-key-inst_footer {
    background: rgba(8,12,30,0.92) !important;
    border: 1px solid rgba(150,165,200,0.16) !important;
    border-left: 2px solid rgba(201,162,39,0.5) !important;
}
.st-key-inst_footer .footer-text strong { color: #d6dcee !important; }
.st-key-inst_footer .footer-text span { color: #8b98b8 !important; }
.st-key-inst_footer .footer-text .powered { color: #566079 !important; font-size: 0.68rem; }

.sidebar-inst { border-bottom: 1px solid rgba(150,165,200,0.16); }
.sidebar-inst p { color: #8b98b8 !important; }
.sidebar-inst p b { color: #c9a227 !important; }

/* Scrollbar del sidebar: tema oscuro */
[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div:first-child {
    scrollbar-color: rgba(150, 165, 200, 0.3) transparent;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb,
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
    background: rgba(150, 165, 200, 0.3);
    border-radius: 3px;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb:hover,
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb:hover {
    background: rgba(150, 165, 200, 0.55);
}
"""

# ── CSS modo CLARO: tema institucional limpio ───────────────────────────────
_CSS_LIGHT = """
.stApp {
    background: linear-gradient(180deg, #f7f9ff 0%, #eef2fb 55%, #e8edf8 100%) !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f1f4fc 100%) !important;
    border-right: 1px solid #d3ddf0;
}
[data-testid="stSidebar"] * { color: #22314f !important; }

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    color: #14418f !important;
}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div { color: #2b3b58; }

[data-testid="stMetric"], [data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #d8e1f2;
    box-shadow: 0 1px 4px rgba(30,60,130,0.08);
}
[data-testid="stMetricValue"] { color: #14418f !important; }
[data-testid="stMetricLabel"] { color: #5a6e93 !important; }

.stTabs [role="tab"] { color: #5a6e93 !important; }
.stTabs [aria-selected="true"] {
    color: #14418f !important;
    border-bottom-color: #2a63be !important;
}

[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #dbe3f3;
    border-radius: 8px;
}

[data-testid="stAlert"] { border: 1px solid #c9d7f0; }

hr { border-color: #d3ddf0 !important; }

.st-key-inst_header {
    background: #ffffff !important;
    border: 1px solid #d3ddf0 !important;
    border-top: 2px solid #a3821f !important;
    box-shadow: 0 1px 6px rgba(30,60,130,0.06);
}
.st-key-inst_header .titles .eyebrow { color: #8a6d15 !important; }
.st-key-inst_header .titles h2 { color: #14418f !important; }
.st-key-inst_header .titles p { color: #5a6e93 !important; }

.st-key-inst_footer {
    background: #ffffff !important;
    border: 1px solid #d8e1f2 !important;
    border-left: 2px solid #a3821f !important;
}
.st-key-inst_footer .footer-text strong { color: #14418f !important; }
.st-key-inst_footer .footer-text span { color: #5a6e93 !important; }
.st-key-inst_footer .footer-text .powered { color: #8a9ab8 !important; font-size: 0.68rem; }

.sidebar-inst { border-bottom: 1px solid #d3ddf0; }
.sidebar-inst p { color: #5a6e93 !important; }
.sidebar-inst p b { color: #14418f !important; }

/* Scrollbar del sidebar: tema claro */
[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div:first-child {
    scrollbar-color: rgba(30, 80, 180, 0.3) transparent;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb,
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
    background: rgba(30, 80, 180, 0.3);
    border-radius: 3px;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb:hover,
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb:hover {
    background: rgba(30, 80, 180, 0.55);
}
"""

st.markdown(
    "<style>" + _CSS_SHARED + (_CSS_DARK if _IS_DARK else _CSS_LIGHT) + "</style>",
    unsafe_allow_html=True,
)


_PARCELA_COLUMNS = [
    "id", "region", "comuna", "latitude", "longitude", "area_ha",
    "is_cherry", "confidence", "detection_date", "ndvi_mean", "ndre_mean",
    "model_version",
]


def _empty_parcelas_df() -> pd.DataFrame:
    """DataFrame vacío pero con las columnas esperadas (evita KeyError aguas abajo)."""
    return pd.DataFrame(columns=_PARCELA_COLUMNS)


# Tope de filas a traer del backend. Con miles de parcelas (catastros densos),
# MarkerCluster en el mapa soporta bien este volumen; el límite real lo pone
# la API (Query ge=1, le=20000 en /parcelas/).
FETCH_LIMIT = 10000


# --- Datos reales desde la API (PostGIS) ---
@st.cache_data(ttl=10, show_spinner=False)
def fetch_parcelas_from_api(api_url: str) -> tuple[pd.DataFrame, Optional[str], Optional[int]]:
    """
    Trae las parcelas realmente persistidas (subidas vía /upload/shapefile o
    /upload/enrich/submit). TTL corto (10s) para que un análisis recién hecho
    aparezca rápido sin golpear la API en cada rerun de Streamlit.

    Returns:
        (DataFrame, error_msg, total_count). DataFrame vacío (con columnas)
        si no hay parcelas o si la API no responde — en ese caso error_msg
        trae el motivo. total_count es el conteo real en la base de datos
        (puede ser mayor a len(DataFrame) si se truncó por FETCH_LIMIT).
    """
    try:
        resp = httpx.get(
            f"{api_url}/parcelas/",
            params={"only_cherry": "false", "limit": FETCH_LIMIT},
            timeout=30.0,
        )
        if resp.status_code != 200:
            return _empty_parcelas_df(), f"La API respondió {resp.status_code}.", None

        total_count = None
        try:
            count_resp = httpx.get(
                f"{api_url}/parcelas/count", params={"only_cherry": "false"}, timeout=10.0,
            )
            if count_resp.status_code == 200:
                total_count = count_resp.json().get("total")
        except Exception:
            pass  # el conteo es informativo — si falla, seguimos sin él

        rows = resp.json()
        if not rows:
            return _empty_parcelas_df(), None, total_count
        df = pd.DataFrame(rows)
        df["detection_date"] = pd.to_datetime(df["detection_date"])
        return df, None, total_count
    except httpx.ConnectError:
        return _empty_parcelas_df(), f"No se pudo conectar a la API en `{api_url}`.", None
    except Exception as exc:
        return _empty_parcelas_df(), f"Error inesperado al consultar la API: {exc}", None


@st.cache_data(ttl=10, show_spinner=False)
def fetch_parcelas_geojson(
    api_url: str,
    confidence_min: float = 0.0,
    only_cherry: bool = True,
    limit: int = 3000,
) -> Optional[dict]:
    """
    Trae los polígonos reales de parcelas (geometría completa del shapefile,
    no solo el centroide) como GeoJSON FeatureCollection.  Cacheado 10s
    (mismo TTL que fetch_parcelas_from_api para que ambos se actualicen juntos).
    """
    try:
        resp = httpx.get(
            f"{api_url}/parcelas/geojson",
            params={
                "only_cherry": str(only_cherry).lower(),
                "confidence_min": confidence_min,
                "limit": limit,
            },
            timeout=30.0,
        )
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


@st.cache_data(ttl=10, show_spinner=False)
def fetch_verificacion_geojson(
    api_url: str,
    only_cherry: bool = False,
    limit: int = 5000,
) -> Optional[dict]:
    """
    Trae la "capa de verificación": geometrías ORIGINALES del shapefile subido
    (ground truth de catastro, p.ej. columna ESPECIE con "CEREZO"/"VID DE MESA"),
    independiente de los polígonos inferidos por el Random Forest. Cacheado 10s.
    """
    try:
        resp = httpx.get(
            f"{api_url}/parcelas/verificacion/geojson",
            params={"only_cherry": str(only_cherry).lower(), "limit": limit},
            timeout=30.0,
        )
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _init_earth_engine() -> bool:
    """
    Inicializa Google Earth Engine una sola vez por proceso (cacheado con
    st.cache_resource, no se vuelve a ejecutar en cada rerun del script).
    Devuelve True si la inicialización fue exitosa, False en caso contrario
    (credenciales no configuradas, proyecto sin habilitar, etc.) — nunca
    lanza una excepción que pueda tumbar el dashboard.
    """
    try:
        import ee

        project_id = os.environ.get("GEE_PROJECT_ID")
        key_path = os.environ.get("GEE_SERVICE_ACCOUNT_KEY_PATH")
        email = os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL")

        if key_path and email and Path(key_path).exists():
            credentials = ee.ServiceAccountCredentials(email, key_path)
            ee.Initialize(credentials, project=project_id)
        else:
            ee.Initialize(project=project_id)
        return True
    except Exception:
        return False


@st.cache_data(ttl=3600, show_spinner=False)
def get_gee_sentinel2_tile_url(
    bbox: tuple[float, float, float, float],
    date_start: str = "2024-09-01",
    date_end: str = "2024-12-31",
) -> Optional[str]:
    """
    Devuelve la URL de tiles XYZ de un composite Sentinel-2 (color real) sobre
    `bbox`, calculado server-side en Google Earth Engine, o None si GEE no
    está disponible/configurado. Cacheado 1h para no golpear la API en cada
    rerun del dashboard.
    """
    if not _init_earth_engine():
        return None
    try:
        import ee

        region = ee.Geometry.BBox(*bbox)
        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(region)
            .filterDate(date_start, date_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        )
        image = collection.median().clip(region)
        vis_params = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000}
        map_id = image.getMapId(vis_params)
        return map_id["tile_fetcher"].url_format
    except Exception as exc:
        logger_msg = f"No se pudo obtener la capa Sentinel-2 de GEE: {exc}"
        print(logger_msg)  # visible en logs del contenedor; no interrumpe la UI
        return None


def create_map(
    parcelas_df: pd.DataFrame,
    gee_tile_url: Optional[str] = None,
    geojson: Optional[dict] = None,
    verificacion_geojson: Optional[dict] = None,
) -> folium.Map:
    """
    Crea el mapa interactivo de parcelas detectadas.

    Si `geojson` tiene features (polígonos reales del shapefile), los dibuja
    como formas geométricas completas con folium.GeoJson — exactamente como
    aparecen en QGIS/Google Maps (borde verde para cerezos, naranja para no).
    Si no hay geometría disponible, cae a marcadores de círculo.

    `verificacion_geojson` es la "capa de verificación": las geometrías
    ORIGINALES del shapefile (ground truth declarado, p.ej. columna ESPECIE),
    independiente de los polígonos que infiere el Random Forest. Se dibuja en
    magenta — un color de alto contraste frente al verde/naranja de la capa
    de inferencia y frente a los tonos típicos de una imagen satelital — para
    poder comparar visualmente inferencia vs. dato declarado.
    """
    from folium.plugins import MarkerCluster

    center_lat = parcelas_df["latitude"].mean()
    center_lon = parcelas_df["longitude"].mean()

    # Tiles acordes al tema activo (antes siempre OpenStreetMap claro,
    # que chocaba con el tema oscuro de la app)
    # zoom_control=False: el control +/- por defecto de Leaflet nace en
    # top-left, justo donde vive el overlay HUD (_add_map_hud_overlay) — se
    # re-agrega ahí mismo en bottom-right (misma esquina que usa la Vista
    # Táctica 3D para sus controles de zoom) para que no se tapen.
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=8,
        tiles="CartoDB dark_matter" if _IS_DARK else "CartoDB positron",
        zoom_control=False,
    )

    m.fit_bounds([
        [parcelas_df["latitude"].min(), parcelas_df["longitude"].min()],
        [parcelas_df["latitude"].max(), parcelas_df["longitude"].max()],
    ])

    if gee_tile_url:
        folium.TileLayer(
            tiles=gee_tile_url,
            attr="Google Earth Engine · Sentinel-2",
            name="🛰️ Sentinel-2 (GEE)",
            overlay=True,
            control=True,
        ).add_to(m)

    features = geojson.get("features", []) if geojson else []

    if features:
        # ── Polígonos reales (geometría completa del shapefile) ───────────
        # Separa cerezos de no-cerezos para poder asignar colores distintos
        # y tener layers independientes en el LayerControl.
        cherry_feats = [f for f in features if f["properties"].get("is_cherry")]
        other_feats  = [f for f in features if not f["properties"].get("is_cherry")]

        def _style_cherry(feat):
            conf = feat["properties"].get("confidence", 0.5)
            return {
                "fillColor": "#00cc44",
                "color": "#00ff55",
                "weight": 1.5,
                "fillOpacity": max(0.25, min(0.65, conf * 0.7)),
            }

        def _style_other(feat):
            return {
                "fillColor": "#ff9900",
                "color": "#ffcc00",
                "weight": 1.0,
                "fillOpacity": 0.20,
            }

        tooltip_fields = ["confidence", "area_ha", "model_version"]
        tooltip_aliases = ["Confianza", "Área (ha)", "Origen"]

        if cherry_feats:
            n_cherry = len(cherry_feats)
            folium.GeoJson(
                {"type": "FeatureCollection", "features": cherry_feats},
                name=f"🌸 Cerezos ({n_cherry})",
                style_function=_style_cherry,
                tooltip=folium.GeoJsonTooltip(
                    fields=tooltip_fields,
                    aliases=tooltip_aliases,
                    style="font-size:12px;",
                ),
                popup=folium.GeoJsonPopup(
                    fields=["id", "confidence", "area_ha", "region"],
                    aliases=["ID", "Confianza", "Área (ha)", "Región"],
                ),
            ).add_to(m)

        if other_feats:
            n_other = len(other_feats)
            folium.GeoJson(
                {"type": "FeatureCollection", "features": other_feats},
                name=f"🟡 No cerezo ({n_other})",
                style_function=_style_other,
                tooltip=folium.GeoJsonTooltip(
                    fields=tooltip_fields,
                    aliases=tooltip_aliases,
                    style="font-size:11px;",
                ),
            ).add_to(m)

    else:
        # ── Fallback: círculos en el centroide (sin geometría disponible) ──
        cluster = MarkerCluster(name="Parcelas").add_to(m)
        for _, row in parcelas_df.iterrows():
            color = "green" if row["is_cherry"] else "red"
            popup_html = (
                f"<b>Parcela #{row['id']}</b><br>"
                f"Región: {row['region']}<br>"
                f"Área: {row['area_ha']} ha<br>"
                f"Confianza: {row['confidence']:.1%}<br>"
                f"{'🌸 Cerezo' if row['is_cherry'] else '❌ No es cerezo'}"
            )
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=max(5, row["area_ha"] / 3),
                color=color, fill=True, fill_color=color, fill_opacity=0.6,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"#{row['id']} - {row['confidence']:.0%}",
            ).add_to(cluster)

    verificacion_feats = verificacion_geojson.get("features", []) if verificacion_geojson else []
    if verificacion_feats:
        # ── Capa de verificación: geometrías ORIGINALES del shapefile ──────
        # Color de alto contraste (magenta) para distinguirla a simple vista
        # de la capa de inferencia RF (verde/naranja). Se dibuja siempre que
        # haya datos, independiente de si hubo o no geojson de inferencia.
        def _style_verificacion(feat):
            return {
                "fillColor": "#e600e6",
                "color": "#ff33ff",
                "weight": 2.0,
                "dashArray": "4, 3",
                "fillOpacity": 0.15,
            }

        folium.GeoJson(
            {"type": "FeatureCollection", "features": verificacion_feats},
            name=f"🔍 Capa de Verificación ({len(verificacion_feats)})",
            style_function=_style_verificacion,
            tooltip=folium.GeoJsonTooltip(
                fields=["especie", "area_ha", "region"],
                aliases=["Especie", "Área (ha)", "Región"],
                style="font-size:12px;",
            ),
            popup=folium.GeoJsonPopup(
                fields=["id", "especie", "is_cherry", "area_ha", "region", "comuna", "source_filename"],
                aliases=["ID", "Especie", "¿Cerezo?", "Área (ha)", "Región", "Comuna", "Archivo origen"],
            ),
        ).add_to(m)

    return m


# ═════════════════════════════════════════════════════════════════════════════
# VISTA TÁCTICA 3D (MapLibre GL JS)
#
# Renderiza el mapa de parcelas con estética de "battle camp" de videojuego:
#  - Terreno 3D real (DEM Terrarium de AWS Open Data) con perspectiva inclinada.
#  - Imagen satelital Esri World Imagery como base (+ capa Sentinel-2 GEE opcional).
#  - Un waypoint holográfico por parcela: diamante flotante + haz de luz +
#    anillo pulsante en el suelo + etiqueta con barra de confianza.
#  - Polígonos extruidos en 3D — la altura y el color codifican el rango
#    de confianza del Random Forest (alta ≥85% cian, media 60-85% naranja,
#    baja <60% rojo).
#
# Se genera como HTML autocontenido y se inyecta con st.components.v1.html —
# el dashboard sigue sin importar nada de src/api|models.
# ═════════════════════════════════════════════════════════════════════════════

# Máximo de waypoints HTML animados (los polígonos extruidos sí se dibujan
# todos — van por GPU; los marcadores DOM son lo único costoso).
_MAX_WAYPOINTS = 120

_MAP3D_TEMPLATE = r"""
<link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet"/>
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<style>
  html, body { margin:0; padding:0; height:100%; background:#050810; overflow:hidden; }
  #map3d { position:absolute; inset:0; }
  .vignette {
    position:absolute; inset:0; pointer-events:none; z-index:5;
    background: radial-gradient(ellipse at center, transparent 42%, rgba(2,5,15,.8) 100%);
    box-shadow: inset 0 0 180px 50px rgba(0,0,0,.5);
  }

  /* ── HUD ──────────────────────────────────────────────────────────────── */
  .hud-top {
    position:absolute; top:12px; left:12px; z-index:10; pointer-events:none;
    font-family:'Segoe UI', Arial, sans-serif;
  }
  .hud-title {
    display:inline-block;
    background: linear-gradient(90deg, rgba(8,14,36,.94), rgba(8,14,36,.55) 75%, transparent);
    border-left:3px solid #35e0ff;
    color:#eaf2ff; padding:8px 34px 8px 14px;
    font-size:13px; font-weight:700; letter-spacing:3px; text-transform:uppercase;
    text-shadow:0 0 12px rgba(53,224,255,.45);
  }
  .hud-sub {
    margin-top:4px; color:#8fb6e8; font-size:10px; letter-spacing:1.6px;
    text-transform:uppercase; padding-left:16px;
  }
  .hud-area {
    display:inline-block; margin-top:8px;
    background: rgba(8,14,36,.9);
    border-left:3px solid #2dff8f;
    padding:6px 16px 6px 14px;
    box-shadow:0 4px 14px rgba(0,0,0,.35);
  }
  .hud-area-value {
    display:block; color:#eaf2ff; font-size:21px; font-weight:800;
    letter-spacing:.5px; line-height:1.15;
    text-shadow:0 0 10px rgba(45,255,143,.45);
  }
  .hud-area-label {
    display:block; margin-top:1px; color:#8fb6e8; font-size:9px;
    letter-spacing:2px; text-transform:uppercase;
  }
  .hud-btns { position:absolute; top:12px; right:52px; z-index:10; display:flex; gap:6px; }
  .hud-btn {
    pointer-events:auto; cursor:pointer;
    background:rgba(10,16,40,.85); border:1px solid rgba(90,160,255,.4);
    color:#bcd6ff; border-radius:3px; padding:6px 10px;
    font:600 10px 'Segoe UI', Arial, sans-serif; letter-spacing:1.5px; text-transform:uppercase;
  }
  .hud-btn:hover { background:rgba(40,80,160,.7); }
  .hud-btn.active { border-color:#35e0ff; color:#35e0ff; box-shadow:0 0 8px rgba(53,224,255,.4); }

  .hud-legend {
    position:absolute; bottom:16px; left:12px; z-index:10; pointer-events:none;
    background:rgba(8,12,30,.85); border:1px solid rgba(120,180,255,.25);
    border-left:3px solid #35e0ff; border-radius:4px; padding:8px 14px 9px 11px;
    font-family:'Segoe UI', Arial, sans-serif;
  }
  .lg-t { color:#9fc3f0; font-size:9px; letter-spacing:2px; text-transform:uppercase; margin-bottom:5px; }
  .lg-r { display:flex; align-items:center; gap:7px; color:#dfe8ff; font-size:10.5px; margin-top:3px; letter-spacing:.5px; }
  .lg-r i {
    width:10px; height:10px; border-radius:50%; flex:none;
    box-shadow:0 0 6px currentColor;
  }
  .lg-r i.dash { border-radius:0; height:0; border-top:2px dashed #ff33ff; background:none; box-shadow:none; }
  .lg-r i.flat { border-radius:2px; box-shadow:none; }

  /* ── Waypoints holográficos ───────────────────────────────────────────── */
  .wp {
    display:flex; flex-direction:column; align-items:center;
    font-family:'Segoe UI', Arial, sans-serif; cursor:pointer;
    --c:#ffa02f;
  }
  .wp.t-high { --c:#35e0ff; }
  .wp.t-mid  { --c:#ffa02f; }
  .wp.t-low  { --c:#ff4d5e; }

  .wp-label {
    display:flex; align-items:center; gap:6px; white-space:nowrap;
    background:rgba(8,12,30,.9); border:1px solid rgba(160,200,255,.28);
    border-left:3px solid var(--c);
    padding:3px 8px; margin-bottom:5px;
    box-shadow:0 0 10px rgba(0,0,0,.55);
  }
  .wp-name { color:#f2f6ff; font-size:10px; font-weight:700; letter-spacing:1.6px; }
  .wp-bar  { width:36px; height:4px; background:rgba(255,255,255,.16); overflow:hidden; }
  .wp-bar i { display:block; height:100%; background:var(--c); box-shadow:0 0 6px var(--c); }
  .wp-conf { color:var(--c); font-size:9px; font-weight:700; letter-spacing:.5px; }

  .wp-diamond {
    width:15px; height:24px; background:#ffffff;
    clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%);
    filter: drop-shadow(0 0 7px var(--c)) drop-shadow(0 0 2px rgba(255,255,255,.9));
    animation: wpFloat 2.6s ease-in-out infinite;
  }
  .wp-beam {
    width:1.5px; height:24px; margin-top:-2px;
    background: linear-gradient(to bottom, rgba(255,255,255,.85), rgba(255,255,255,0));
  }
  .wp-ring { position:relative; width:58px; height:20px; margin-top:-3px; }
  .wp-ring span {
    position:absolute; inset:0; border-radius:50%;
    border:2px solid var(--c);
    box-shadow:0 0 10px var(--c), inset 0 0 8px var(--c);
  }
  .wp-ring span.base  { opacity:.95; }
  .wp-ring span.pulse { animation: ringPulse 2.4s ease-out infinite; }
  .wp-ring span.p2    { animation-delay:1.2s; }
  .wp-ring .dot {
    position:absolute; left:50%; top:50%; width:6px; height:6px; margin:-3px 0 0 -3px;
    background:var(--c); border-radius:50%; box-shadow:0 0 9px var(--c);
  }
  @keyframes wpFloat  { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-6px); } }
  @keyframes ringPulse { 0% { transform:scale(.35); opacity:.95; } 100% { transform:scale(1.75); opacity:0; } }

  /* ── Popups ───────────────────────────────────────────────────────────── */
  .maplibregl-popup-content {
    background:rgba(8,14,34,.94) !important; color:#dfe8ff;
    border:1px solid rgba(120,180,255,.35); border-radius:6px;
    box-shadow:0 0 18px rgba(40,120,255,.25);
    font-family:'Segoe UI', Arial, sans-serif; padding:10px 14px;
  }
  .maplibregl-popup-anchor-bottom .maplibregl-popup-tip { border-top-color:rgba(8,14,34,.94) !important; }
  .maplibregl-popup-anchor-top .maplibregl-popup-tip { border-bottom-color:rgba(8,14,34,.94) !important; }
  .maplibregl-popup-close-button { color:#8fb6e8; font-size:16px; }
  .pp-t { color:#35e0ff; font-size:11px; font-weight:700; letter-spacing:2px; text-transform:uppercase;
          border-bottom:1px solid rgba(120,180,255,.25); padding-bottom:4px; margin-bottom:6px; }
  .pp-r { display:flex; justify-content:space-between; gap:18px; font-size:11px; margin-top:3px; }
  .pp-r span { color:#8fb6e8; }
  .pp-r b { color:#f2f6ff; font-weight:600; }
</style>

<div id="map3d"></div>
<div class="vignette"></div>
<div class="hud-top">
  <div class="hud-title">◤ Detección de Cerezos · Vista Táctica</div>
  <div class="hud-sub" id="hudSub"></div>
  <div class="hud-area">
    <span class="hud-area-value" id="hudAreaValue">—</span>
    <span class="hud-area-label">hectáreas detectadas (total)</span>
  </div>
</div>
<div class="hud-btns">
  <button class="hud-btn active" id="btnTerrain">⛰ Terreno 3D</button>
  <button class="hud-btn" id="btnOrbit">⟳ Órbita</button>
  <button class="hud-btn" id="btnReset">⌂ Reset</button>
</div>
<div class="hud-legend">
  <div class="lg-t">Rango de confianza</div>
  <div class="lg-r"><i style="color:#35e0ff;background:#35e0ff"></i> Alta &nbsp;≥ 85%</div>
  <div class="lg-r"><i style="color:#ffa02f;background:#ffa02f"></i> Media &nbsp;60 – 85%</div>
  <div class="lg-r"><i style="color:#ff4d5e;background:#ff4d5e"></i> Baja &nbsp;&lt; 60%</div>
  <div class="lg-r"><i class="flat" style="background:#96a0b5"></i> No cerezo</div>
  <div class="lg-r"><i class="dash"></i> Verificación (ground truth)</div>
</div>

<script>
const P = __PAYLOAD__;

function tierOf(c) {
  return c >= 0.85 ? ['t-high', 'ALTA'] : c >= 0.6 ? ['t-mid', 'MEDIA'] : ['t-low', 'BAJA'];
}

const style = {
  version: 8,
  sources: {
    sat: {
      type: 'raster', tileSize: 256, maxzoom: 19,
      tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
      attribution: 'Esri, Maxar, Earthstar Geographics'
    },
    dem: {
      type: 'raster-dem', tileSize: 256, maxzoom: 13, encoding: 'terrarium',
      tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'],
      attribution: 'Terreno: Mapzen / AWS Open Data'
    }
  },
  layers: [
    { id: 'bg', type: 'background', paint: { 'background-color': '#050810' } },
    { id: 'sat', type: 'raster', source: 'sat',
      paint: { 'raster-saturation': -0.2, 'raster-brightness-max': 0.92 } }
  ]
};

const map = new maplibregl.Map({
  container: 'map3d',
  style: style,
  bounds: P.bounds,
  fitBoundsOptions: { padding: { top: 100, bottom: 70, left: 70, right: 70 }, maxZoom: 14.5 },
  pitch: 60,
  bearing: -20,
  maxPitch: 80,
  antialias: true
});
map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right');

let HOME = null;
map.once('idle', function () {
  HOME = { center: map.getCenter(), zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing() };
});

function popupHtml(w, tname) {
  const pct = Math.round((w.conf || 0) * 100);
  let h = '<div class="pp-t">🌸 Parcela #' + (w.id != null ? w.id : '—') + '</div>' +
          '<div class="pp-r"><span>Confianza</span><b>' + pct + '% · ' + tname + '</b></div>';
  if (w.area != null && !isNaN(parseFloat(w.area)))
    h += '<div class="pp-r"><span>Área</span><b>' + parseFloat(w.area).toFixed(2) + ' ha</b></div>';
  if (w.region) h += '<div class="pp-r"><span>Región</span><b>' + w.region + '</b></div>';
  return h;
}

function addWaypoints() {
  P.waypoints.forEach(function (w) {
    const t = tierOf(w.conf);
    const pct = Math.round((w.conf || 0) * 100);
    const el = document.createElement('div');
    el.className = 'wp ' + t[0];
    el.innerHTML =
      '<div class="wp-label">' +
        '<span class="wp-name">PARCELA ' + (w.id != null ? w.id : '—') + '</span>' +
        '<span class="wp-bar"><i style="width:' + pct + '%"></i></span>' +
        '<span class="wp-conf">' + pct + '%</span>' +
      '</div>' +
      '<div class="wp-diamond"></div>' +
      '<div class="wp-beam"></div>' +
      '<div class="wp-ring"><span class="base"></span><span class="pulse"></span>' +
      '<span class="pulse p2"></span><div class="dot"></div></div>';
    el.addEventListener('click', function (ev) {
      ev.stopPropagation();
      new maplibregl.Popup({ offset: 26 })
        .setLngLat([w.lon, w.lat])
        .setHTML(popupHtml(w, t[1]))
        .addTo(map);
      map.flyTo({ center: [w.lon, w.lat], zoom: Math.max(map.getZoom(), 14), duration: 1200 });
    });
    new maplibregl.Marker({ element: el, anchor: 'bottom' })
      .setLngLat([w.lon, w.lat])
      .addTo(map);
  });
}

map.on('load', function () {
  try { map.setTerrain({ source: 'dem', exaggeration: 1.35 }); } catch (e) {}
  try {
    map.setSky({
      'sky-color': '#0b1a3a', 'horizon-color': '#274b7a', 'fog-color': '#0a1530',
      'sky-horizon-blend': 0.55, 'horizon-fog-blend': 0.6, 'fog-ground-blend': 0.75
    });
  } catch (e) {}

  if (P.gee_tile_url) {
    map.addSource('gee', { type: 'raster', tiles: [P.gee_tile_url], tileSize: 256,
                           attribution: 'Google Earth Engine · Sentinel-2' });
    map.addLayer({ id: 'gee', type: 'raster', source: 'gee', paint: { 'raster-opacity': 0.85 } });
  }

  const confExpr = ['coalesce', ['to-number', ['get', 'confidence']], 0.5];
  const tierColor = ['step', confExpr, '#ff4d5e', 0.6, '#ffa02f', 0.85, '#35e0ff'];

  map.addSource('parcelas', { type: 'geojson', data: P.geojson });
  // No-cerezos: bloques bajos grises, solo contexto.
  map.addLayer({
    id: 'otros-ext', type: 'fill-extrusion', source: 'parcelas',
    filter: ['!=', ['get', 'is_cherry'], true],
    paint: { 'fill-extrusion-color': '#96a0b5', 'fill-extrusion-height': 25,
             'fill-extrusion-opacity': 0.4 }
  });
  // Cerezos: altura y color según el rango de confianza del RF.
  map.addLayer({
    id: 'parcelas-ext', type: 'fill-extrusion', source: 'parcelas',
    filter: ['==', ['get', 'is_cherry'], true],
    paint: {
      'fill-extrusion-color': tierColor,
      'fill-extrusion-height': ['+', 40, ['*', confExpr, 320]],
      'fill-extrusion-opacity': 0.78
    }
  });
  map.addLayer({
    id: 'parcelas-line', type: 'line', source: 'parcelas',
    paint: { 'line-color': tierColor, 'line-width': 1.6, 'line-opacity': 0.95 }
  });

  if (P.verificacion && P.verificacion.features && P.verificacion.features.length) {
    map.addSource('verif', { type: 'geojson', data: P.verificacion });
    map.addLayer({ id: 'verif-fill', type: 'fill', source: 'verif',
                   paint: { 'fill-color': '#e600e6', 'fill-opacity': 0.08 } });
    map.addLayer({ id: 'verif-line', type: 'line', source: 'verif',
                   paint: { 'line-color': '#ff33ff', 'line-width': 2,
                            'line-dasharray': [2, 2], 'line-opacity': 0.9 } });
  }

  if (P.prob) {
    if (P.prob.png_b64 && P.prob.bounds) {
      const b = P.prob.bounds;  // [lon_min, lat_min, lon_max, lat_max]
      map.addSource('prob-img', {
        type: 'image', url: 'data:image/png;base64,' + P.prob.png_b64,
        coordinates: [[b[0], b[3]], [b[2], b[3]], [b[2], b[1]], [b[0], b[1]]]
      });
      map.addLayer({ id: 'prob-img', type: 'raster', source: 'prob-img',
                     paint: { 'raster-opacity': 0.35 } }, 'otros-ext');
    }
    if (P.prob.poligonos && P.prob.poligonos.features && P.prob.poligonos.features.length) {
      map.addSource('prob-poly', { type: 'geojson', data: P.prob.poligonos });
      map.addLayer({
        id: 'prob-poly', type: 'fill-extrusion', source: 'prob-poly',
        paint: { 'fill-extrusion-color': '#2dff8f',
                 'fill-extrusion-height': ['+', 30, ['*', confExpr, 220]],
                 'fill-extrusion-opacity': 0.7 }
      });
    }
  }

  // Popup al hacer clic en un polígono extruido.
  map.on('click', 'parcelas-ext', function (e) {
    const p = e.features[0].properties;
    const conf = parseFloat(p.confidence || 0);
    new maplibregl.Popup()
      .setLngLat(e.lngLat)
      .setHTML(popupHtml({ id: p.id, conf: conf, area: p.area_ha, region: p.region }, tierOf(conf)[1]))
      .addTo(map);
  });
  map.on('mouseenter', 'parcelas-ext', function () { map.getCanvas().style.cursor = 'pointer'; });
  map.on('mouseleave', 'parcelas-ext', function () { map.getCanvas().style.cursor = ''; });

  addWaypoints();
});

// ── HUD: contadores y botones ────────────────────────────────────────────────
document.getElementById('hudSub').textContent =
  P.counts.wp_shown + ' waypoints' +
  (P.counts.wp_total > P.counts.wp_shown ? ' (de ' + P.counts.wp_total + ')' : '') +
  ' · ' + P.counts.poly + ' polígonos cerezo · Sentinel-2 / ' + P.model_label;

document.getElementById('hudAreaValue').textContent =
  (P.area_total_ha || 0).toLocaleString('es-CL', {minimumFractionDigits: 1, maximumFractionDigits: 1});

let terrainOn = true;
document.getElementById('btnTerrain').addEventListener('click', function () {
  terrainOn = !terrainOn;
  try { map.setTerrain(terrainOn ? { source: 'dem', exaggeration: 1.35 } : null); } catch (e) {}
  this.classList.toggle('active', terrainOn);
});

let orbiting = false;
function orbitStep() {
  if (!orbiting) return;
  map.setBearing(map.getBearing() + 0.05);
  requestAnimationFrame(orbitStep);
}
document.getElementById('btnOrbit').addEventListener('click', function () {
  orbiting = !orbiting;
  this.classList.toggle('active', orbiting);
  if (orbiting) orbitStep();
});
map.on('mousedown', function () { if (orbiting) { orbiting = false; document.getElementById('btnOrbit').classList.remove('active'); } });

document.getElementById('btnReset').addEventListener('click', function () {
  if (HOME) map.easeTo(Object.assign({}, HOME, { duration: 900 }));
});
</script>
"""


def _geom_bbox_center(geometry: dict) -> Optional[tuple[float, float]]:
    """Centro del bounding box de una geometría GeoJSON (lon, lat) — ancla del waypoint."""
    coords: list[tuple[float, float]] = []

    def _walk(c):
        if isinstance(c, (list, tuple)):
            if len(c) >= 2 and isinstance(c[0], (int, float)) and isinstance(c[1], (int, float)):
                coords.append((float(c[0]), float(c[1])))
            else:
                for sub in c:
                    _walk(sub)

    _walk((geometry or {}).get("coordinates", []))
    if not coords:
        return None
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return (min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2


def _display_model_label(parcelas_df: pd.DataFrame) -> str:
    """
    Nombre legible del algoritmo que efectivamente generó las detecciones
    visibles (derivado de `model_version`, mayoría entre las parcelas
    cargadas) — antes el HUD de la Vista Táctica 3D decía "Random Forest"
    siempre, aunque el modelo promovido a producción fuera XGBoost.
    """
    if parcelas_df.empty or "model_version" not in parcelas_df.columns:
        return "Random Forest"
    versiones = parcelas_df["model_version"].dropna()
    if versiones.empty:
        return "Random Forest"
    version = str(versiones.mode().iat[0]).lower()
    if "xgboost" in version:
        return "XGBoost"
    if "random_forest" in version or "rf_" in version or version.startswith("rf"):
        return "Random Forest"
    return str(versiones.mode().iat[0])


def _total_detected_area_ha(parcelas_df: pd.DataFrame, geojson: Optional[dict]) -> float:
    """
    Superficie total (ha) de las parcelas de cerezo detectadas — suma sobre
    los polígonos reales del geojson (`area_ha` por geometría) cuando hay
    datos vectoriales; si no, cae a la suma sobre el DataFrame de parcelas.
    Mismo criterio "solo cerezo" que usan los waypoints y el conteo de
    polígonos de la Vista Táctica 3D.
    """
    features = (geojson or {}).get("features", []) if geojson else []
    cherry_feats = [f for f in features if (f.get("properties") or {}).get("is_cherry")]
    if cherry_feats:
        return float(sum(float(f["properties"].get("area_ha") or 0) for f in cherry_feats))
    if not parcelas_df.empty and "is_cherry" in parcelas_df.columns:
        return float(parcelas_df.loc[parcelas_df["is_cherry"], "area_ha"].sum())
    return 0.0


def _count_cherry_polygons(parcelas_df: pd.DataFrame, geojson: Optional[dict]) -> int:
    """Cantidad de parcelas de cerezo detectadas — mismo criterio que
    `_total_detected_area_ha` (geojson real si está disponible, si no el
    DataFrame). Compartido entre la Vista Táctica 3D y el overlay 2D."""
    features = (geojson or {}).get("features", []) if geojson else []
    if features:
        return sum(1 for f in features if (f.get("properties") or {}).get("is_cherry"))
    if not parcelas_df.empty and "is_cherry" in parcelas_df.columns:
        return int(parcelas_df["is_cherry"].sum())
    return 0


_MAP_HUD_OVERLAY_TEMPLATE = """
<div style="
    position:absolute; top:12px; left:12px; z-index:1000; pointer-events:none;
    font-family:'Segoe UI', Arial, sans-serif;">
  <div style="
      display:inline-block; background:linear-gradient(90deg, rgba(8,14,36,.94), rgba(8,14,36,.55) 75%, transparent);
      border-left:3px solid #35e0ff; color:#eaf2ff; padding:8px 34px 8px 14px;
      font-size:13px; font-weight:700; letter-spacing:3px; text-transform:uppercase;
      text-shadow:0 0 12px rgba(53,224,255,.45);">
    ◤ Detección de Cerezos · Vista Clásica 2D
  </div>
  <div style="
      margin-top:4px; color:#8fb6e8; font-size:10px; letter-spacing:1.6px;
      text-transform:uppercase; padding-left:16px;">
    {n_poly} polígonos cerezo · Sentinel-2 / {model_label}
  </div>
  <div style="
      display:inline-block; margin-top:8px; background:rgba(8,14,36,.9);
      border-left:3px solid #2dff8f; padding:6px 16px 6px 14px;
      box-shadow:0 4px 14px rgba(0,0,0,.35);">
    <span style="
        display:block; color:#eaf2ff; font-size:21px; font-weight:800;
        letter-spacing:.5px; line-height:1.15; text-shadow:0 0 10px rgba(45,255,143,.45);">
      {area_total_ha}
    </span>
    <span style="
        display:block; margin-top:1px; color:#8fb6e8; font-size:9px;
        letter-spacing:2px; text-transform:uppercase;">
      hectáreas detectadas (total)
    </span>
  </div>
</div>
"""


def _add_map_hud_overlay(mapa: folium.Map, parcelas_df: pd.DataFrame, geojson: Optional[dict]) -> None:
    """
    Inyecta sobre el mapa Folium el mismo panel informativo (título, conteo
    de polígonos, modelo y hectáreas totales detectadas) que ya muestra la
    Vista Táctica 3D — para que ambas vistas comuniquen lo mismo a primera
    vista. Se agrega como HTML crudo al `<body>` que genera Folium (flota
    sobre el mapa vía position:absolute, igual que hace Leaflet con sus
    propios controles).
    """
    overlay_html = _MAP_HUD_OVERLAY_TEMPLATE.format(
        n_poly=_count_cherry_polygons(parcelas_df, geojson),
        model_label=html.escape(_display_model_label(parcelas_df)),
        area_total_ha=f"{_total_detected_area_ha(parcelas_df, geojson):,.1f}".replace(",", "."),
    )
    mapa.get_root().html.add_child(folium.Element(overlay_html))

    # El control +/- nativo de Leaflet se desactivó (zoom_control=False en
    # create_map) porque nacía en top-left, tapado por el overlay de arriba.
    # Se re-agrega acá en bottom-right — misma esquina que usa la Vista
    # Táctica 3D para sus controles de zoom — así ambas vistas son consistentes.
    #
    # Ojo: folium renderiza los `Element` de `.html` ANTES del <script> que
    # define la variable del mapa (`var {mapa.get_name()} = L.map(...)`), así
    # que ejecutar esto de inmediato falla con "{mapa.get_name()} is not
    # defined" y el control de zoom nunca se agrega. Se difiere a
    # window.onload (dispara después de que el script del mapa ya corrió).
    zoom_control_js = f"""
    <script>
    window.addEventListener('load', function() {{
        L.control.zoom({{position: 'bottomright'}}).addTo({mapa.get_name()});
    }});
    </script>
    """
    mapa.get_root().html.add_child(folium.Element(zoom_control_js))


def _build_waypoints(
    parcelas_df: pd.DataFrame,
    geojson: Optional[dict],
) -> tuple[list[dict], int]:
    """
    Construye la lista de waypoints (uno por parcela cerezo) para la vista 3D.
    Prefiere los polígonos reales del geojson (ancla = centro del bbox de cada
    geometría); si no hay, cae a los centroides del DataFrame. Ordena por
    confianza descendente y trunca a _MAX_WAYPOINTS (los marcadores HTML
    animados son costosos en DOM; los polígonos sí se dibujan todos).

    Returns:
        (waypoints, total_antes_de_truncar)
    """
    wps: list[dict] = []
    features = (geojson or {}).get("features", [])

    if features:
        for f in features:
            props = f.get("properties", {}) or {}
            if not props.get("is_cherry", True):
                continue  # waypoints solo para detecciones de cerezo
            center = _geom_bbox_center(f.get("geometry") or {})
            if center is None:
                continue
            try:
                conf = float(props.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            try:
                area = float(props.get("area_ha")) if props.get("area_ha") is not None else None
            except (TypeError, ValueError):
                area = None
            wps.append({
                "id": props.get("id"),
                "lon": center[0],
                "lat": center[1],
                "conf": conf,
                "area": area,
                "region": str(props.get("region") or ""),
            })
    else:
        df = parcelas_df
        if df["is_cherry"].any():
            df = df[df["is_cherry"]]
        for _, row in df.iterrows():
            wps.append({
                "id": int(row["id"]) if pd.notna(row["id"]) else None,
                "lon": float(row["longitude"]),
                "lat": float(row["latitude"]),
                "conf": float(row["confidence"]) if pd.notna(row["confidence"]) else 0.0,
                "area": float(row["area_ha"]) if pd.notna(row["area_ha"]) else None,
                "region": str(row["region"] or ""),
            })

    total = len(wps)
    wps.sort(key=lambda w: (w["conf"], w["area"] or 0.0), reverse=True)
    return wps[:_MAX_WAYPOINTS], total


def create_map_3d(
    parcelas_df: pd.DataFrame,
    geojson: Optional[dict] = None,
    verificacion_geojson: Optional[dict] = None,
    gee_tile_url: Optional[str] = None,
    prob_overlay: Optional[dict] = None,
) -> str:
    """
    Genera el HTML autocontenido de la vista táctica 3D (MapLibre GL JS).

    `prob_overlay` ya no se usa (la inferencia interactiva por bbox se
    eliminó junto con la integración de GeoCropAI) — se mantiene el
    parámetro con default None por compatibilidad con la plantilla JS.
    """
    waypoints, wp_total = _build_waypoints(parcelas_df, geojson)

    margin = 0.02
    bounds = [
        [float(parcelas_df["longitude"].min()) - margin,
         float(parcelas_df["latitude"].min()) - margin],
        [float(parcelas_df["longitude"].max()) + margin,
         float(parcelas_df["latitude"].max()) + margin],
    ]

    n_poly = _count_cherry_polygons(parcelas_df, geojson)

    payload = {
        "bounds": bounds,
        "geojson": geojson or {"type": "FeatureCollection", "features": []},
        "verificacion": verificacion_geojson or {"type": "FeatureCollection", "features": []},
        "waypoints": waypoints,
        "gee_tile_url": gee_tile_url,
        "prob": prob_overlay,
        "counts": {"wp_shown": len(waypoints), "wp_total": wp_total, "poly": n_poly},
        "model_label": _display_model_label(parcelas_df),
        "area_total_ha": round(_total_detected_area_ha(parcelas_df, geojson), 1),
    }

    # `default=str` cubre tipos numpy/fechas residuales; el replace evita que
    # un "</script>" accidental dentro de los datos rompa el bloque <script>.
    payload_json = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    return _MAP3D_TEMPLATE.replace("__PAYLOAD__", payload_json)


def plot_time_series(parcela_id: int) -> go.Figure:
    """Genera gráfico de series temporales para una parcela."""
    months = pd.date_range("2024-01-01", periods=12, freq="ME")
    rng = np.random.default_rng(parcela_id)

    # Perfil fenológico simulado del cerezo
    base = 0.3 + 0.4 * np.sin(np.linspace(0, 2 * np.pi, 12) - np.pi / 3)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=months,
            y=base + rng.normal(0, 0.03, 12),
            mode="lines+markers",
            name="NDVI",
            line=dict(color="#2ecc71", width=2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=months,
            y=base * 0.65 + rng.normal(0, 0.02, 12),
            mode="lines+markers",
            name="NDRE",
            line=dict(color="#3498db", width=2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=months,
            y=base * 0.8 + rng.normal(0, 0.025, 12),
            mode="lines+markers",
            name="EVI",
            line=dict(color="#e74c3c", width=2),
        )
    )

    fig.update_layout(
        title=f"Serie Temporal - Parcela #{parcela_id}",
        xaxis_title="Fecha",
        yaxis_title="Valor del Índice",
        hovermode="x unified",
        height=400,
    )

    return _themed_fig(fig)


# ── Logo CEN (Centro Espacial Nacional) en base64 ───────────────────────────
# El PNG es un wordmark horizontal (914×339, aspect ratio ~2.7:1) — muy
# distinto al escudo FACH (alto y angosto). Fijar solo `width` como antes
# (70px, igual que FACH) lo dejaba de ~26px de alto: ilegible. Se fija un
# `width` mayor pensado para este aspect ratio y se deja `height` automático.
_cen_b64 = _img_to_b64(str(_LOGO_CEN_PATH))
_CEN_IMG_TAG = (
    f'<img src="data:image/png;base64,{_cen_b64}" width="120" '
    'style="max-width:100%;height:auto;" alt="CEN">'
    if _cen_b64 else ""
)

# El emblema FACH se retiró del layout heredado porque aparecía roto y no es
# necesario para el flujo GIS. GeoCrop Studio tampoco depende de imágenes de
# marca incrustadas.
_fach_img_tag = ""

# Cargar datos reales ANTES de construir los filtros del sidebar.
parcelas, _fetch_err, _total_count = fetch_parcelas_from_api(API_URL)
_truncated = _total_count is not None and _total_count > len(parcelas)

# Opciones del filtro de región: las 16 regiones oficiales de Chile siempre
# disponibles (para que el filtro sea útil aunque aún no haya parcelas en
# todas), más cualquier valor de región presente en los datos que no calce
# con el listado oficial (p.ej. catastros con nombres no estandarizados).
_data_regions = set(parcelas["region"].dropna().unique().tolist()) if not parcelas.empty else set()
_extra_regions = sorted(_data_regions - set(CHILE_REGIONS))
_known_regions = CHILE_REGIONS + _extra_regions

# --- SIDEBAR ---
# Bloque institucional con clases CSS (no estilos inline): los colores los
# resuelve el tema activo (claro/oscuro) y las imágenes escalan por CSS.
st.sidebar.markdown(
    f"""
    <div class="sidebar-inst">
      {_fach_img_tag}{_CEN_IMG_TAG}
      <p><b>Fuerza Aérea de Chile</b><br>
      Centro Espacial Nacional<br>
      Dept. de Data Science</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.title("Detección de Cerezos")
st.sidebar.markdown("---")

# Filtros
st.sidebar.header("Filtros")
region_filter = st.sidebar.multiselect(
    "Región",
    _known_regions,
    default=[],
    help="Sin selección = todas las regiones. Lista completa de las 16 "
         "regiones de Chile, más cualquier región adicional detectada en "
         "los datos analizados.",
)

confidence_filter = st.sidebar.slider(
    "Confianza mínima", 0.0, 1.0, 0.6, 0.05
)

area_filter = st.sidebar.slider(
    "Área (ha)", 0.0, 100.0, (0.0, 100.0)
)

only_cherry = st.sidebar.checkbox("Solo cerezos detectados", value=True)

st.sidebar.markdown("---")
st.sidebar.header("Google Earth Engine")
show_gee_layer = st.sidebar.checkbox(
    "Mostrar capa Sentinel-2 (GEE)",
    value=False,
    help="Composite de color real calculado server-side en Google Earth Engine. "
         "Requiere GEE_PROJECT_ID y credenciales de cuenta de servicio configuradas en .env.",
)
show_verificacion_layer = st.sidebar.checkbox(
    "🔍 Mostrar capa de verificación",
    value=True,
    help="Geometrías ORIGINALES declaradas en los shapefiles subidos (ground "
         "truth, p.ej. columna ESPECIE con \"CEREZO\"/\"VID DE MESA\"), en magenta — "
         "para comparar visualmente contra los polígonos inferidos por el Random Forest.",
)
st.sidebar.markdown("---")
st.sidebar.header("Resumen")

# --- MAIN CONTENT ---
# Banner institucional: st.columns() nativas dentro de un container con key
# (evita reconstruir el layout en un div propio, que rompía el HTML en
# Streamlit) — el key= genera la clase .st-key-inst_header que estiliza
# el panel completo como un "membrete" institucional.
with st.container(key="inst_header"):
    _hdr_col2, _hdr_col3 = st.columns([1.6, 9.4])
    with _hdr_col2:
        st.markdown(_CEN_IMG_TAG, unsafe_allow_html=True)
    with _hdr_col3:
        st.markdown(
            "<div class='titles'>"
            "<span class='eyebrow'>Fuerza Aérea de Chile &nbsp;·&nbsp; "
            "Centro Espacial Nacional</span>"
            "<h2>Sistema de Detección de Plantaciones de Cerezos</h2>"
            "<p>Departamento de Data Science<br>"
            "<span class='detail'>Detección y análisis de huertos de cerezos mediante "
            "imágenes satelitales Sentinel-2 y un modelo Random Forest multitemporal "
            "(Google Earth Engine).</span></p>"
            "</div>",
            unsafe_allow_html=True,
        )

if _fetch_err:
    st.warning(f"⚠️ {_fetch_err} Mostrando el panel sin datos de parcelas.")
elif _truncated:
    st.info(
        f"ℹ️ Mostrando las {len(parcelas):,} parcelas más recientes de "
        f"**{_total_count:,} en total**. Usa los filtros para acotar la "
        "vista (los KPIs y el mapa reflejan solo lo cargado)."
    )

# Aplicar filtros (región vacía = sin filtrar, no "ocultar todo")
filtered = parcelas.copy()
if not filtered.empty:
    if region_filter:
        filtered = filtered[filtered["region"].isin(region_filter)]
    filtered = filtered[
        (filtered["confidence"] >= confidence_filter)
        & (filtered["area_ha"] >= area_filter[0])
        & (filtered["area_ha"] <= area_filter[1])
    ]
    if only_cherry:
        filtered = filtered[filtered["is_cherry"]]

# --- KPIs ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Parcelas Detectadas", len(filtered))
with col2:
    cherry_count = filtered["is_cherry"].sum()
    st.metric("Cerezos Confirmados", cherry_count)
with col3:
    total_area = filtered["area_ha"].sum()
    st.metric("Superficie Total", f"{total_area:.1f} ha")
with col4:
    avg_confidence = filtered["confidence"].mean()
    st.metric("Confianza Promedio", f"{avg_confidence:.1%}")

st.markdown("---")

# --- TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["⌖ Mapa", "▲ Análisis", "⇄ Comparación", "▦ Estadísticas", "⇧ Cargar Datos", "⚙ Gestor de Modelos"]
)

# --- TAB 1: Mapa ---
with tab1:
    st.subheader("Mapa de Parcelas Detectadas")

    if not filtered.empty:
        margin = 0.3
        bbox = (
            float(filtered["longitude"].min() - margin),
            float(filtered["latitude"].min() - margin),
            float(filtered["longitude"].max() + margin),
            float(filtered["latitude"].max() + margin),
        )

        map_style = st.radio(
            "Estilo del mapa",
            ["🛰️ Vista Táctica 3D", "🗺️ Vista Clásica 2D"],
            horizontal=True,
            help="La vista 3D muestra un waypoint holográfico por parcela "
                 "(color según su rango de confianza: alta ≥85% cian, media 60-85% "
                 "naranja, baja <60% rojo), polígonos extruidos en 3D y terreno "
                 "real con perspectiva. La 2D es el mapa Folium clásico.",
        )
        use_3d = map_style.startswith("🛰️")

        gee_tile_url = None
        if show_gee_layer:
            with st.spinner("Cargando capa Sentinel-2 desde Google Earth Engine…"):
                gee_tile_url = get_gee_sentinel2_tile_url(bbox)
                if gee_tile_url is None:
                    st.warning(
                        "⚠️ No se pudo cargar la capa de Google Earth Engine. "
                        "Verifica `GEE_PROJECT_ID` / `GEE_SERVICE_ACCOUNT_EMAIL` / "
                        "`GEE_SERVICE_ACCOUNT_KEY_PATH` en `.env`."
                    )

        # Cargar polígonos reales (geometría completa del shapefile, no solo centroides)
        parcelas_geojson = fetch_parcelas_geojson(
            API_URL,
            confidence_min=float(confidence_filter),
            only_cherry=bool(only_cherry),
        )

        # Capa de verificación: geometrías ORIGINALES del shapefile (ground truth)
        verificacion_geojson = (
            fetch_verificacion_geojson(API_URL) if show_verificacion_layer else None
        )

        # La inferencia interactiva por bbox (RF píxel a píxel en vivo) se
        # eliminó junto con la integración de GeoCropAI: la vía de inferencia
        # productiva ahora es el batch de región completa
        # (scripts/geocropai_run_batch.py), que escribe directo a `parcelas`.
        # Los polígonos de cerezos ya se ven en las capas de abajo sin overlay
        # adicional.
        prob_overlay: Optional[dict] = None

        if use_3d:
            # ── Vista táctica 3D: waypoints holográficos + terreno ─────────
            html_3d = create_map_3d(
                filtered,
                geojson=parcelas_geojson,
                verificacion_geojson=verificacion_geojson,
                gee_tile_url=gee_tile_url,
                prob_overlay=prob_overlay,
            )
            components.html(html_3d, height=720)
            st.caption(
                "🖱️ Arrastrar: mover · **Ctrl + arrastrar** (o clic derecho): rotar/inclinar · "
                "rueda: zoom · clic en un waypoint o polígono: detalle de la parcela · "
                "botones ⛰/⟳/⌂: terreno 3D, órbita automática y vista inicial."
            )
        else:
            # ── Vista clásica 2D (Folium) ──────────────────────────────────
            mapa = create_map(
                filtered,
                gee_tile_url=gee_tile_url,
                geojson=parcelas_geojson,
                verificacion_geojson=verificacion_geojson,
            )

            # Siempre hay al menos la capa "Parcelas" (MarkerCluster) que vale
            # la pena poder apagar/encender.
            folium.LayerControl().add_to(mapa)
            _add_map_hud_overlay(mapa, filtered, parcelas_geojson)

            st_folium(mapa, use_container_width=True, height=640)
    elif parcelas.empty:
        st.info(
            "📭 Todavía no hay parcelas analizadas. Ve a la pestaña "
            "**📁 Cargar Datos**, sube un shapefile y analízalo — aparecerá "
            "aquí automáticamente."
        )
    else:
        st.warning("No hay parcelas que coincidan con los filtros actuales del sidebar.")

    # Tabla de datos
    st.subheader("Detalle de Parcelas")
    st.dataframe(
        filtered[
            ["id", "region", "comuna", "area_ha", "confidence", "ndvi_mean", "is_cherry"]
        ].rename(
            columns={
                "id": "ID",
                "region": "Región",
                "comuna": "Comuna",
                "area_ha": "Área (ha)",
                "confidence": "Confianza",
                "ndvi_mean": "NDVI",
                "is_cherry": "Cerezo",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# --- TAB 2: Análisis ---
with tab2:
    st.subheader("Análisis de Series Temporales")

    if not filtered.empty:
        selected_parcela = st.selectbox(
            "Seleccionar parcela",
            filtered["id"].tolist(),
            format_func=lambda x: f"Parcela #{x}",
        )

        fig_ts = plot_time_series(selected_parcela)
        st.plotly_chart(fig_ts, use_container_width=True)

        # Distribución de índices
        st.subheader("Distribución de Índices Espectrales")
        col1, col2 = st.columns(2)

        with col1:
            fig_ndvi = px.histogram(
                filtered, x="ndvi_mean", nbins=15, title="Distribución NDVI",
                color_discrete_sequence=["#2ecc71"],
            )
            st.plotly_chart(_themed_fig(fig_ndvi), use_container_width=True)

        with col2:
            fig_ndre = px.histogram(
                filtered, x="ndre_mean", nbins=15, title="Distribución NDRE",
                color_discrete_sequence=["#3498db"],
            )
            st.plotly_chart(_themed_fig(fig_ndre), use_container_width=True)

# --- TAB 3: Comparación ---
with tab3:
    st.subheader("Comparación de Parcelas")

    if len(filtered) >= 2:
        selected_ids = st.multiselect(
            "Seleccionar parcelas a comparar (2-5)",
            filtered["id"].tolist(),
            default=filtered["id"].tolist()[:3],
            max_selections=5,
        )

        if len(selected_ids) >= 2:
            compare_df = filtered[filtered["id"].isin(selected_ids)]

            fig_compare = go.Figure()
            for _, row in compare_df.iterrows():
                fig_compare.add_trace(
                    go.Bar(
                        name=f"Parcela #{row['id']}",
                        x=["NDVI", "NDRE", "Confianza"],
                        y=[row["ndvi_mean"], row["ndre_mean"], row["confidence"]],
                    )
                )

            fig_compare.update_layout(
                barmode="group",
                title="Comparación de Índices",
                yaxis_title="Valor",
                height=400,
            )
            st.plotly_chart(_themed_fig(fig_compare), use_container_width=True)
    else:
        st.info("Se necesitan al menos 2 parcelas para comparar.")

# --- TAB 4: Estadísticas ---
with tab4:
    st.subheader("Estadísticas por Región")

    if not filtered.empty:
        stats = (
            filtered.groupby("region")
            .agg(
                parcelas=("id", "count"),
                cerezos=("is_cherry", "sum"),
                area_total=("area_ha", "sum"),
                ndvi_prom=("ndvi_mean", "mean"),
                conf_prom=("confidence", "mean"),
            )
            .reset_index()
        )

        fig_stats = px.bar(
            stats,
            x="region",
            y="area_total",
            color="region",
            title="Superficie por Región (ha)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(_themed_fig(fig_stats), use_container_width=True)

        # Tendencias
        st.subheader("Tendencia Histórica")
        years = [2019, 2020, 2021, 2022, 2023, 2024]
        superficie = [3200, 3450, 3800, 4100, 4350, 4552]

        fig_trend = px.line(
            x=years,
            y=superficie,
            title="Evolución de Superficie de Cerezos (ha)",
            labels={"x": "Año", "y": "Superficie (ha)"},
            markers=True,
        )
        fig_trend.update_traces(line_color="#e74c3c")
        st.plotly_chart(_themed_fig(fig_trend), use_container_width=True)

# --- TAB 5: Cargar Datos ---
with tab5:
    st.subheader("📁 Cargar Shapefile para Análisis")

    st.markdown(
        """
        Sube los archivos de tu shapefile para clasificar cada geometría como
        plantación de cerezos o no, con el algoritmo que elijas más abajo.

        **Formatos aceptados:**
        | Extensión | Descripción |
        |-----------|-------------|
        | `.zip`    | ZIP con todos los componentes del shapefile |
        | `.shp`    | Geometrías del shapefile |
        | `.dbf`    | Atributos / tabla de datos |
        | `.prj`    | Sistema de referencia de coordenadas |
        | `.shx`    | Índice espacial |
        | `.cpg`    | Codificación de caracteres |
        | `.qmd`    | Metadatos (QGIS) |

        > **Tip:** Para mejores resultados, incluye columnas con índices espectrales
        > como `NDVI`, `NDRE`, `SAVI`, `EVI`, `GNDVI` o valores de banda
        > (`B02`, `B03`, `B04`, `B05`, `B08`, `B11`).
        """
    )

    uploaded_files = st.file_uploader(
        "Selecciona los archivos del shapefile",
        type=["zip", "shp", "dbf", "prj", "shx", "cpg", "qmd"],
        accept_multiple_files=True,
        key="shapefile_uploader",
    )

    _ALGORITMOS_CARGA = {"Random Forest": "random_forest", "XGBoost": "xgboost"}
    algoritmo_carga_label = st.radio(
        "Algoritmo a usar",
        list(_ALGORITMOS_CARGA.keys()),
        horizontal=True,
        key="upload_model_type",
        help="Aplica cuando el shapefile trae columna de especie/cultivo (modo "
             "CATASTRO): se entrena este algoritmo al vuelo con los datos reales "
             "del archivo. Si el shapefile NO trae esa columna (modo ESPECTRAL, "
             "el caso típico tras enriquecer con GEE), siempre se usa el modelo "
             "que esté promovido a producción en el Gestor de Modelos — este "
             "selector no lo reemplaza.",
    )
    model_type_carga = _ALGORITMOS_CARGA[algoritmo_carga_label]

    # ── Configuración de enriquecimiento multitemporal (Google Earth Engine) ──
    with st.expander("⚙️ Opciones Google Earth Engine (para enriquecimiento multitemporal)"):
        col_d1, col_d2 = st.columns(2)
        date_reference_year = col_d1.number_input(
            "Año del ciclo agrícola", min_value=2018, max_value=2030,
            value=2024, step=1,
            help="Ciclo agrícola real (invierno→otoño) a consultar en Sentinel-2. Debe ser un ciclo ya completo.",
        )
        feature_suffix = col_d2.text_input(
            "Sufijo de columnas del modelo", value="23",
            help="Debe coincidir con el sufijo usado al entrenar el modelo (ver Fase 0). No cambiar salvo que se reentrene.",
        )

    col_btn1, col_btn2, col_status = st.columns([1, 1.5, 3])
    analyze_clicked = col_btn1.button(
        f"🔍 Analizar con {algoritmo_carga_label}",
        type="primary",
        disabled=not uploaded_files,
        help="Usa solo los atributos del shapefile (área, especie, geometría)",
    )
    enrich_clicked = col_btn2.button(
        "🛰️ Enriquecer + Analizar",
        type="secondary",
        disabled=not uploaded_files,
        help="Calcula features multitemporales vía Google Earth Engine y analiza "
             "con el modelo pre-entrenado en producción (modo espectral) o con el "
             "algoritmo elegido arriba (modo catastro)",
    )

    # ── Resultado persistido entre reruns (cualquier widget de la página
    # dispara un rerun completo de Streamlit; sin session_state, el
    # resultado desaparecía en cuanto el usuario tocaba cualquier otro
    # control — eso es lo que se percibía como "la interfaz se reinicia
    # y se pierde el progreso") ─────────────────────────────────────────
    st.session_state.setdefault("upload_result", None)
    new_result_data = None  # solo se llena si ESTE run produjo un resultado nuevo

    if analyze_clicked and uploaded_files:
        with st.spinner(f"Enviando archivos y ejecutando {algoritmo_carga_label}…"):
            try:
                files_payload = [
                    ("files", (f.name, f.getvalue(), "application/octet-stream"))
                    for f in uploaded_files
                ]
                response = httpx.post(
                    f"{API_URL}/upload/shapefile",
                    files=files_payload,
                    params={"model_type": model_type_carga},
                    headers=API_HEADERS,
                    timeout=120.0,
                )
                if response.status_code == 200:
                    new_result_data = response.json()
                else:
                    try:
                        detail = response.json().get("detail", response.text)
                    except Exception:
                        detail = response.text
                    st.error(f"Error {response.status_code}: {detail}")
            except httpx.ConnectError:
                st.error(f"No se pudo conectar a la API en `{API_URL}`.")

    elif enrich_clicked and uploaded_files:
        # ── Patrón asíncrono: submit → polling ──────────────────────────
        st.info(
            "🛰️ **Enviando shapefile para enriquecimiento multitemporal (Google Earth Engine)…**  \n"
            "Se calculan 5 composites estacionales server-side. Esto puede tardar 2-5 min."
        )
        try:
            files_payload = [
                ("files", (f.name, f.getvalue(), "application/octet-stream"))
                for f in uploaded_files
            ]
            submit_resp = httpx.post(
                f"{API_URL}/upload/enrich/submit",
                files=files_payload,
                params={
                    "date_reference_year": int(date_reference_year),
                    "feature_suffix":      feature_suffix,
                    "model_type":          model_type_carga,
                },
                headers=API_HEADERS,
                timeout=30.0,   # solo para el submit inicial, muy rápido
            )
            if submit_resp.status_code != 202:
                st.error(f"Error al iniciar job: {submit_resp.json().get('detail', submit_resp.text)}")
            else:
                job_id = submit_resp.json()["job_id"]
                st.success(f"✅ Job enviado · ID: `{job_id[:8]}…`")

                # ── Polling ────────────────────────────────────────────
                import time
                progress_placeholder = st.empty()
                status_placeholder   = st.empty()
                max_wait_secs = 600
                poll_interval = 5
                elapsed = 0

                while elapsed < max_wait_secs:
                    time.sleep(poll_interval)
                    elapsed += poll_interval
                    try:
                        poll_resp = httpx.get(
                            f"{API_URL}/upload/enrich/status/{job_id}",
                            headers=API_HEADERS,
                            timeout=15.0,
                        )
                        job_data = poll_resp.json()
                    except Exception:
                        status_placeholder.warning("⏳ Esperando respuesta de la API…")
                        continue

                    job_status = job_data.get("status", "pending")
                    progress   = job_data.get("progress", [])

                    if progress:
                        progress_placeholder.markdown(
                            "**Progreso:**\n" + "\n".join(f"- {p}" for p in progress[-8:])
                        )

                    status_placeholder.info(
                        f"⏳ Estado: **{job_status}** · {elapsed}s transcurridos"
                    )

                    if job_status == "done":
                        status_placeholder.empty()
                        progress_placeholder.empty()
                        new_result_data = job_data["result"]
                        # Limpiar job de la API
                        try:
                            httpx.delete(f"{API_URL}/upload/enrich/job/{job_id}", headers=API_HEADERS, timeout=5.0)
                        except Exception:
                            pass
                        break

                    elif job_status == "error":
                        status_placeholder.empty()
                        progress_placeholder.empty()
                        st.error(f"❌ Error en el enriquecimiento: {job_data.get('error', 'desconocido')}")
                        break
                else:
                    st.error("⏰ Tiempo de espera agotado (10 min). Revisa los logs de la API.")

        except httpx.ConnectError:
            st.error(f"No se pudo conectar a la API en `{API_URL}`.")

    if new_result_data is not None:
        st.session_state["upload_result"] = new_result_data

    data = st.session_state.get("upload_result")
    if data is not None:
        if st.button("🗑️ Limpiar resultados"):
            st.session_state["upload_result"] = None
            st.rerun()

        modo = data.get("modo", "espectral")
        st.success(f"✅ Análisis completado · Modo: **{modo.upper()}** · {data.get('modelo', '')}")

        if data.get("aviso_model_type"):
            st.warning(f"⚠️ {data['aviso_model_type']}")

        # ── Escena GEE (si modo enriquecido) ───────────────────────
        if "escena_gee" in data:
            sc = data["escena_gee"]
            st.info(
                f"🛰️ **Google Earth Engine** · ciclo agrícola "
                f"{sc.get('date_reference_year', '')} "
                f"· sufijo columnas: `{sc.get('feature_suffix', '')}` "
                f"· {sc.get('n_features', 0)} features calculadas"
            )
            cols_added = data.get("columnas_espectrales_añadidas", [])
            if cols_added:
                with st.expander(f"✅ {len(cols_added)} columnas espectrales añadidas"):
                    st.write(", ".join(cols_added))

        # ══════════════════════════════════════════════════════════
        # MODO CATASTRO (con o sin enriquecimiento)
        # ══════════════════════════════════════════════════════════
        if modo in ("catastro", "enriquecido_catastro"):
            cs = data.get("catastro_stats", {})
            mt = data.get("metricas_entrenamiento") or {}

            enriq = "con índices Sentinel-2" if modo == "enriquecido_catastro" \
                    else "con features geométricas"
            st.info(
                f"🗂️ **Catastro frutal detectado** — columna: "
                f"`{data.get('columna_especie', '?')}` | "
                f"RF entrenado **{enriq}** (80% train / 20% test)"
            )

            st.markdown("### 📊 Estadísticas del catastro")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total parcelas",     cs.get("total_parcelas", 0))
            c2.metric("Cerezos (real)",      cs.get("parcelas_cerezo_real", 0))
            c3.metric("Superficie cerezos",  f"{cs.get('superficie_cerezo_ha', 0):.1f} ha")
            c4.metric("Superficie total",    f"{cs.get('superficie_total_ha', 0):.1f} ha")

            if mt:
                st.markdown("### 🎯 Métricas del modelo RF (test 20%)")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Accuracy",       f"{mt.get('accuracy',0):.1%}")
                m2.metric("Precision",      f"{mt.get('precision',0):.1%}")
                m3.metric("Recall",         f"{mt.get('recall',0):.1%}")
                m4.metric("F1-Score",       f"{mt.get('f1_score',0):.1%}")
                m5.metric("Accuracy total", f"{data.get('accuracy_dataset_completo',0):.1%}")

                col_cm, col_fi = st.columns(2)
                with col_cm:
                    cm = mt.get("confusion_matrix", [])
                    if cm:
                        import plotly.figure_factory as ff
                        cm_fig = ff.create_annotated_heatmap(
                            z=cm, x=["No-Cerezo", "Cerezo"],
                            y=["No-Cerezo", "Cerezo"],
                            colorscale="Greens", showscale=True,
                        )
                        cm_fig.update_layout(
                            title="Matriz de confusión (test)",
                            xaxis_title="Predicción", yaxis_title="Real", height=300,
                        )
                        st.plotly_chart(_themed_fig(cm_fig), use_container_width=True)

                with col_fi:
                    top_feat = mt.get("top_features", [])
                    if top_feat:
                        feat_df = pd.DataFrame(top_feat)
                        fig_fi = px.bar(
                            feat_df, x="importance", y="feature", orientation="h",
                            title="Top features del RF",
                            color="importance", color_continuous_scale="Greens",
                        )
                        fig_fi.update_layout(height=300, yaxis=dict(autorange="reversed"))
                        st.plotly_chart(_themed_fig(fig_fi), use_container_width=True)

            with st.expander("🌳 Distribución de especies"):
                col_sp1, col_sp2 = st.columns(2)
                with col_sp1:
                    st.markdown("**Cerezo:**")
                    for sp, cnt in cs.get("especies_cerezo", {}).items():
                        st.write(f"- {sp}: **{cnt}** parcelas")
                with col_sp2:
                    st.markdown("**Otras especies (top 10):**")
                    for sp, cnt in sorted(
                        cs.get("otras_especies", {}).items(), key=lambda x: -x[1]
                    )[:10]:
                        st.write(f"- {sp}: {cnt}")

        # ══════════════════════════════════════════════════════════
        # MODO ESPECTRAL / GENÉRICO
        # ══════════════════════════════════════════════════════════
        elif modo == "enriquecido_espectral":
            # Vino de /enrich/submit: las 50 features GEE ya se usaron tal cual.
            with st.expander(f"🛰️ {len(data.get('features_usadas', []))} features multitemporales usadas (GEE)"):
                st.write(", ".join(data.get("features_usadas", [])) or "—")

        elif modo == "espectral":
            strategy = data.get("estrategia_features", "")
            strategy_desc = data.get("estrategia_descripcion", "")
            _icons = {
                "spectral_direct":      ("🟢", "Índices espectrales directos"),
                "spectral_derived":     ("🟡", "Índices derivados"),
                "numeric_or_geometric": ("🟠", "Datos numéricos/geométricos"),
                "zeros_only":           ("🔴", "Solo geometría"),
            }
            icon, label = _icons.get(strategy, ("ℹ️", strategy))
            st.info(f"{icon} **Estrategia:** {label} — {strategy_desc}")

            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                st.markdown("**Directas:**")
                st.write(", ".join(data.get("features_directas", [])) or "—")
            with col_f2:
                st.markdown("**Derivadas:**")
                st.write(", ".join(data.get("features_derivadas", [])) or "—")
            with col_f3:
                if data.get("features_imputadas_con_0"):
                    st.markdown("**Imputadas con 0:**")
                    st.write(", ".join(data["features_imputadas_con_0"]))

        # ══════════════════════════════════════════════════════════
        # SECCIÓN COMÚN: resumen + tabla + mapa + histograma
        # ══════════════════════════════════════════════════════════
        resumen = data.get("resumen_prediccion") or data.get("resumen", {})
        st.markdown("### Resumen de predicciones")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Geometrías",        resumen.get("total_geometrias", 0))
        c2.metric("Cerezos (RF)",       resumen.get("cerezos_detectados", 0))
        c3.metric("No cerezos (RF)",    resumen.get("no_cerezos", 0))
        c4.metric("Confianza prom.",    f"{resumen.get('confianza_promedio', 0):.1%}")

        resultados = data.get("resultados", [])
        if resultados:
            st.markdown("### Resultados por geometría")
            table_rows = []
            for r in resultados:
                row = {
                    "ID": r["id"],
                    "Lat": r["latitude"],
                    "Lon": r["longitude"],
                    "RF Cerezo": "✅" if r["is_cherry"] else "❌",
                    "Confianza": r["confidence"],
                }
                if "especie_real" in r:
                    row["Especie"] = r["especie_real"]
                    row["Real"] = "✅" if r.get("ground_truth_cherry") else "❌"
                    row["OK"] = "✅" if r["is_cherry"] == r.get("ground_truth_cherry") else "❌"
                table_rows.append(row)

            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            valid_pts = [r for r in resultados if r["latitude"] != 0 and r["longitude"] != 0]
            if valid_pts:
                from folium.plugins import MarkerCluster

                st.markdown(f"### 🗺️ Mapa de predicciones ({len(valid_pts)} geometrías)")
                m_map = folium.Map(
                    location=[np.mean([r["latitude"] for r in valid_pts]),
                              np.mean([r["longitude"] for r in valid_pts])],
                    zoom_start=12,
                    tiles="CartoDB dark_matter" if _IS_DARK else "CartoDB positron",
                )
                m_map.fit_bounds([
                    [min(r["latitude"] for r in valid_pts), min(r["longitude"] for r in valid_pts)],
                    [max(r["latitude"] for r in valid_pts), max(r["longitude"] for r in valid_pts)],
                ])
                cluster_pred = MarkerCluster(name="Predicciones").add_to(m_map)
                for r in valid_pts:
                    color = "green" if r["is_cherry"] else "red"
                    especie = r.get("especie_real", "")
                    correcto = (r["is_cherry"] == r.get("ground_truth_cherry")
                                if "ground_truth_cherry" in r else None)
                    popup_html = (
                        f"<b>#{r['id']}</b><br>"
                        + (f"Especie: {especie}<br>" if especie else "")
                        + f"RF: {'Cerezo ✅' if r['is_cherry'] else 'No-Cerezo ❌'}<br>"
                        + f"Confianza: {r['confidence']:.1%}"
                        + (f"<br>Correcto: {'✅' if correcto else '❌'}"
                           if correcto is not None else "")
                    )
                    folium.CircleMarker(
                        location=[r["latitude"], r["longitude"]], radius=5,
                        color=color, fill=True, fill_color=color, fill_opacity=0.7,
                        popup=folium.Popup(popup_html, max_width=220),
                        tooltip=f"#{r['id']} {especie} {r['confidence']:.0%}",
                    ).add_to(cluster_pred)
                st_folium(m_map, use_container_width=True, height=500)

            if len(resultados) > 1:
                conf_data = pd.DataFrame({
                    "Confianza": [r["confidence"] for r in resultados],
                    "Clase RF":  ["Cerezo" if r["is_cherry"] else "No-Cerezo"
                                  for r in resultados],
                })
                fig_conf = px.histogram(
                    conf_data, x="Confianza", color="Clase RF", nbins=25,
                    title="Distribución de confianza (Random Forest)",
                    color_discrete_map={"Cerezo": "#2ecc71", "No-Cerezo": "#e74c3c"},
                    barmode="overlay",
                )
                fig_conf.update_traces(opacity=0.75)
                st.plotly_chart(_themed_fig(fig_conf), use_container_width=True)

# --- TAB 6: Gestor de Modelos ---
with tab6:
    st.subheader("🧠 Gestor de Modelos de ML")
    st.markdown(
        "Entrena checkpoints candidatos, **importa un modelo ya entrenado** (ej. desde un "
        "notebook aparte) o consulta métricas detalladas por consola — todo sin salir del "
        "dashboard. Ningún candidato reemplaza producción hasta que lo promuevas explícitamente."
    )

    # Se consulta una sola vez y se reutiliza en el selector de la consola CLI
    # y en el historial de candidatos, más abajo.
    try:
        _cand_resp = httpx.get(f"{API_URL}/modelo/candidatos", headers=API_HEADERS, timeout=10.0)
        candidatos = _cand_resp.json() if _cand_resp.status_code == 200 else []
    except Exception:
        candidatos = []

    sub_tab_entrenar, sub_tab_importar, sub_tab_consola = st.tabs(
        ["▶ Entrenar checkpoint", "⇩ Importar modelo", "≡ Consola de métricas"]
    )

    # ═══════════════════════════════════════════════════════════════════════
    # Sub-tab: Entrenar un nuevo checkpoint candidato
    # ═══════════════════════════════════════════════════════════════════════
    with sub_tab_entrenar:
        st.markdown(
            "Entrena un **checkpoint candidato** con el algoritmo e hiperparámetros que "
            "elijas, sobre el mismo dataset (Fase 0 — 50 features multitemporales GEE)."
        )

        ALGORITMOS_DISPONIBLES = {"Random Forest": "random_forest", "XGBoost": "xgboost"}
        nombre_algoritmo = st.selectbox(
            "Algoritmo",
            list(ALGORITMOS_DISPONIBLES.keys()),
            key="gestor_modelos_algoritmo",
            help="Cada algoritmo guarda sus propios checkpoints candidatos; puedes comparar "
                 "modelos de distintos algoritmos entre sí antes de promover uno a producción.",
        )
        model_type = ALGORITMOS_DISPONIBLES[nombre_algoritmo]

        try:
            _defaults_resp = httpx.get(
                f"{API_URL}/modelo/hiperparametros/defecto",
                params={"model_type": model_type}, headers=API_HEADERS, timeout=10.0,
            )
            _defaults = _defaults_resp.json() if _defaults_resp.status_code == 200 else {}
        except Exception:
            _defaults = {}

        if not _defaults.get("produccion_existe", True):
            st.warning("⚠️ Todavía no hay un modelo de producción entrenado.")

        with st.form("form_gestor_modelos"):
            col_h1, col_h2, col_h3 = st.columns(3)

            with col_h1:
                n_estimators = st.slider(
                    "n_estimators (árboles)", 50, 1000,
                    value=int(_defaults.get("n_estimators", 500)), step=50,
                    help="Más árboles = generalmente mejor, pero más lento de entrenar.",
                )

            # Hiperparámetros específicos por algoritmo — solo se muestran (y se
            # envían con valor no-nulo) los relevantes para el modelo elegido.
            max_depth = None
            min_samples_split = 2
            min_samples_leaf = 1
            learning_rate = None
            subsample = None
            colsample_bytree = None

            if model_type == "random_forest":
                with col_h1:
                    sin_limite_profundidad = st.checkbox(
                        "max_depth sin límite", value=_defaults.get("max_depth") is None,
                    )
                    if not sin_limite_profundidad:
                        max_depth = st.slider("max_depth", 1, 100, value=int(_defaults.get("max_depth") or 20))
                with col_h2:
                    min_samples_split = st.slider(
                        "min_samples_split", 2, 50, value=int(_defaults.get("min_samples_split", 2)),
                    )
                    min_samples_leaf = st.slider(
                        "min_samples_leaf", 1, 50, value=int(_defaults.get("min_samples_leaf", 1)),
                    )
            else:  # xgboost
                with col_h1:
                    max_depth = st.slider("max_depth", 1, 20, value=int(_defaults.get("max_depth") or 6))
                with col_h2:
                    learning_rate = st.slider(
                        "learning_rate", 0.01, 0.5, value=float(_defaults.get("learning_rate", 0.1)), step=0.01,
                    )
                    min_samples_leaf = st.slider(
                        "min_child_weight", 1, 50, value=int(_defaults.get("min_samples_leaf", 1)),
                        help="Equivalente XGBoost de min_samples_leaf.",
                    )
                    subsample = st.slider(
                        "subsample", 0.1, 1.0, value=float(_defaults.get("subsample", 0.8)), step=0.05,
                    )
                    colsample_bytree = st.slider(
                        "colsample_bytree", 0.1, 1.0, value=float(_defaults.get("colsample_bytree", 0.8)), step=0.05,
                    )

            with col_h3:
                random_state = st.number_input(
                    "random_state (semilla)", min_value=0, value=int(_defaults.get("random_state", 42)),
                )
                test_size = st.slider(
                    "Proporción de test", 0.05, 0.45,
                    value=float(_defaults.get("test_size", 0.30)), step=0.05,
                )

            nombre_experimento = st.text_input(
                "Nombre del experimento (opcional)",
                placeholder="ej: mas_arboles_menos_profundidad",
            )

            entrenar_clicked = st.form_submit_button("🚀 Entrenar nuevo checkpoint", type="primary")

        if entrenar_clicked:
            with st.spinner(f"Entrenando {nombre_algoritmo} sobre el dataset completo (puede tardar ~30-90s)…"):
                try:
                    train_resp = httpx.post(
                        f"{API_URL}/modelo/entrenar",
                        json={
                            "model_type": model_type,
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_split": min_samples_split,
                            "min_samples_leaf": min_samples_leaf,
                            "random_state": int(random_state),
                            "test_size": test_size,
                            "nombre": nombre_experimento or None,
                            "learning_rate": learning_rate,
                            "subsample": subsample,
                            "colsample_bytree": colsample_bytree,
                        },
                        headers=API_HEADERS,
                        timeout=300.0,
                    )
                    if train_resp.status_code == 200:
                        st.session_state["ultimo_candidato"] = train_resp.json()
                    else:
                        detail = train_resp.json().get("detail", train_resp.text)
                        st.error(f"Error {train_resp.status_code}: {detail}")
                except httpx.ConnectError:
                    st.error(f"No se pudo conectar a la API en `{API_URL}`.")
                except httpx.TimeoutException:
                    st.error("⏰ El entrenamiento tardó más de 5 minutos. Reduce n_estimators e intenta de nuevo.")

        # Resultado del último entrenamiento (persistido en session_state — no
        # desaparece si tocas un filtro del sidebar mientras lo revisas).
        ultimo = st.session_state.get("ultimo_candidato")
        if ultimo:
            st.markdown("---")
            st.markdown(
                f"### ✅ Candidato `{ultimo['candidate_id']}` — *{ultimo['nombre']}* "
                f"({ultimo.get('model_type', 'random_forest')})"
            )
            st.caption(f"Entrenado en {ultimo['elapsed_s']}s")

            m = ultimo["metrics"]
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Accuracy", f"{m['accuracy']:.1%}")
            mc2.metric("Precision", f"{m['precision']:.1%}")
            mc3.metric("Recall", f"{m['recall']:.1%}")
            mc4.metric("F1-Score", f"{m['f1_score']:.1%}")
            roc_auc_ultimo = m.get("roc_auc")
            mc5.metric("ROC-AUC", f"{roc_auc_ultimo:.3f}" if roc_auc_ultimo is not None else "N/A")

            col_cm2, col_fi2 = st.columns(2)
            with col_cm2:
                cm = m.get("confusion_matrix", [])
                if cm:
                    import plotly.figure_factory as ff
                    cm_fig = ff.create_annotated_heatmap(
                        z=cm, x=["No-Cerezo", "Cerezo"], y=["No-Cerezo", "Cerezo"],
                        colorscale="Blues", showscale=True,
                    )
                    cm_fig.update_layout(title="Matriz de confusión (test)", height=300)
                    st.plotly_chart(_themed_fig(cm_fig), use_container_width=True)
            with col_fi2:
                top_feat = ultimo.get("top_features", [])
                if top_feat:
                    feat_df = pd.DataFrame(top_feat)
                    fig_fi2 = px.bar(
                        feat_df, x="importance", y="feature", orientation="h",
                        title="Top 15 features", color="importance", color_continuous_scale="Blues",
                    )
                    fig_fi2.update_layout(height=300, yaxis=dict(autorange="reversed"))
                    st.plotly_chart(_themed_fig(fig_fi2), use_container_width=True)

            if st.button(f"⬆️ Promover `{ultimo['candidate_id']}` a producción", type="primary"):
                try:
                    promote_resp = httpx.post(
                        f"{API_URL}/modelo/promover/{ultimo['candidate_id']}",
                        headers=API_HEADERS, timeout=15.0,
                    )
                    if promote_resp.status_code == 200:
                        st.success("✅ Candidato promovido a producción. Los próximos análisis usarán este checkpoint.")
                        ultimo["promoted"] = True
                    else:
                        st.error(f"Error al promover: {promote_resp.text}")
                except Exception as exc:
                    st.error(f"Error al promover: {exc}")

    # ═══════════════════════════════════════════════════════════════════════
    # Sub-tab: Importar un modelo entrenado externamente (no solo los
    # generados desde el tab "Entrenar checkpoint")
    # ═══════════════════════════════════════════════════════════════════════
    with sub_tab_importar:
        st.info(
            "La importación directa de modelos `.pkl` en el Dashboard se deshabilitó "
            "porque los procesaba dentro de la API. Importa el modelo desde GeoCrop "
            "Studio → «Usar un modelo ya entrenado»; allí se convierte en el worker aislado."
        )

        ultimo_importado = st.session_state.get("ultimo_importado")
        if ultimo_importado:
            st.markdown("---")
            st.markdown(
                f"### 📦 Último modelo importado: `{ultimo_importado['candidate_id']}` "
                f"— *{ultimo_importado['nombre']}* ({ultimo_importado['model_type']})"
            )
            m_imp = ultimo_importado["metrics"]
            if m_imp.get("f1_score") is not None:
                mi1, mi2, mi3, mi4, mi5 = st.columns(5)
                mi1.metric("Accuracy", f"{m_imp['accuracy']:.1%}")
                mi2.metric("Precision", f"{m_imp['precision']:.1%}")
                mi3.metric("Recall", f"{m_imp['recall']:.1%}")
                mi4.metric("F1-Score", f"{m_imp['f1_score']:.1%}")
                roc_imp = m_imp.get("roc_auc")
                mi5.metric("ROC-AUC", f"{roc_imp:.3f}" if roc_imp is not None else "N/A")
            else:
                st.info(f"Sin métricas: {m_imp.get('error', 'no se pudieron calcular.')}")

            if not ultimo_importado.get("promoted") and st.button(
                f"⬆️ Promover `{ultimo_importado['candidate_id']}` a producción",
                type="primary", key="promover_importado",
            ):
                try:
                    promote_resp = httpx.post(
                        f"{API_URL}/modelo/promover/{ultimo_importado['candidate_id']}",
                        headers=API_HEADERS, timeout=15.0,
                    )
                    if promote_resp.status_code == 200:
                        st.success("✅ Modelo importado promovido a producción.")
                        ultimo_importado["promoted"] = True
                    else:
                        st.error(f"Error al promover: {promote_resp.text}")
                except Exception as exc:
                    st.error(f"Error al promover: {exc}")

    # ═══════════════════════════════════════════════════════════════════════
    # Sub-tab: Consola embebida de scripts/model_metrics_cli.py
    # ═══════════════════════════════════════════════════════════════════════
    with sub_tab_consola:
        st.markdown(
            "Ejecuta `scripts/model_metrics_cli.py` (accuracy, precision, recall, F1, "
            "ROC-AUC, matriz de confusión, feature importance) sin abrir una terminal. "
            "La vista **📊 Amigable** muestra *todos* los parámetros con barras de "
            "progreso y porcentajes medibles; la vista **🖥️ Consola** conserva la "
            "salida de texto cruda del CLI."
        )

        # ── Renderizadores de la vista amigable (consumen el --json del CLI) ──

        def _barra_metrica(label: str, valor) -> None:
            """Barra de progreso + porcentaje medible para una métrica en [0, 1]."""
            if valor is None:
                st.progress(0.0, text=f"{label}: N/A")
            else:
                v = min(max(float(valor), 0.0), 1.0)
                st.progress(v, text=f"{label}: {float(valor):.2%}")

        def _f1_de(precision, recall):
            if precision is None or recall is None:
                return None
            if (precision + recall) == 0:
                return 0.0
            return 2 * precision * recall / (precision + recall)

        def _render_evaluacion_amigable(result: dict, con_expanders: bool = True) -> None:
            """
            Vista amigable de un `evaluate`: TODOS los parámetros que reporta el
            CLI, con barras de progreso y porcentajes (métricas globales, matriz
            de confusión con % del test, métricas por clase derivadas de la
            matriz, hiperparámetros, top features y el JSON completo).

            `con_expanders=False` cuando se renderiza dentro de un expander de
            `compare` (Streamlit no permite expanders anidados).
            """
            m = result.get("metrics", {}) or {}

            st.markdown("**⚙️ Parámetros de la evaluación**")
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Algoritmo", str(result.get("model_type", "?")))
            p2.metric("Split de test", f"{float(result.get('test_size', 0)):.0%}")
            p3.metric("random_state", str(result.get("random_state", "—")))
            p4.metric("Muestras de test", f"{int(result.get('n_test_samples', 0)):,}")
            st.caption(
                f"📦 `{result.get('model_path', '?')}` · "
                f"{result.get('n_features', '?')} features de entrada · "
                f"origen del split: {result.get('split_origin', '?')}"
            )

            hp = result.get("hyperparams") or {}
            if hp:
                hp_df = pd.DataFrame({
                    "Hiperparámetro": list(hp.keys()),
                    "Valor": ["(sin límite)" if v is None else str(v) for v in hp.values()],
                })
                if con_expanders:
                    with st.expander(f"🔧 Hiperparámetros del modelo ({len(hp)})"):
                        st.dataframe(hp_df, use_container_width=True, hide_index=True)
                else:
                    st.markdown("**🔧 Hiperparámetros del modelo**")
                    st.dataframe(hp_df, use_container_width=True, hide_index=True)

            st.markdown("**🎯 Métricas globales**")
            for label, key in [
                ("Accuracy", "accuracy"), ("Precision", "precision"),
                ("Recall", "recall"), ("F1-Score", "f1_score"), ("ROC-AUC", "roc_auc"),
            ]:
                _barra_metrica(label, m.get(key))

            cm = m.get("confusion_matrix")
            if cm:
                tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
                total = max(tn + fp + fn + tp, 1)
                st.markdown("**🧮 Matriz de confusión** (con % del total del test)")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("✅ Cerezo acertado (VP)", f"{tp:,}", f"{tp / total:.1%} del test", delta_color="off")
                c2.metric("❌ Cerezo perdido (FN)", f"{fn:,}", f"{fn / total:.1%} del test", delta_color="off")
                c3.metric("⚠️ Falsa alarma (FP)", f"{fp:,}", f"{fp / total:.1%} del test", delta_color="off")
                c4.metric("✅ No-cerezo acertado (VN)", f"{tn:,}", f"{tn / total:.1%} del test", delta_color="off")

                prec_c = tp / (tp + fp) if (tp + fp) else None
                rec_c = tp / (tp + fn) if (tp + fn) else None
                prec_n = tn / (tn + fn) if (tn + fn) else None
                rec_n = tn / (tn + fp) if (tn + fp) else None

                st.markdown("**📐 Métricas por clase** (derivadas de la matriz)")
                col_cer, col_no = st.columns(2)
                with col_cer:
                    st.markdown("🌸 *Cerezo*")
                    _barra_metrica("Precision", prec_c)
                    _barra_metrica("Recall", rec_c)
                    _barra_metrica("F1-Score", _f1_de(prec_c, rec_c))
                with col_no:
                    st.markdown("🟠 *No-Cerezo*")
                    _barra_metrica("Precision", prec_n)
                    _barra_metrica("Recall", rec_n)
                    _barra_metrica("F1-Score", _f1_de(prec_n, rec_n))

            top = result.get("top_features") or []
            if len(top) > 1:
                st.markdown(f"**🧬 Top {len(top)} features más importantes** "
                            "(barra relativa a la feature más importante)")
                max_imp = max(tf["importance"] for tf in top) or 1.0
                for tf in top:
                    st.progress(
                        min(max(tf["importance"] / max_imp, 0.0), 1.0),
                        text=f"{tf['feature']} — importancia {tf['importance']:.2%}",
                    )

            if con_expanders:
                with st.expander("📄 Detalle completo (JSON del CLI)"):
                    st.json(result)

        def _render_comparacion_amigable(resultados: list) -> None:
            """Ranking de `compare` con columnas de progreso + detalle por modelo."""
            if not resultados:
                st.info("No hay modelos para comparar.")
                return
            mejor = resultados[0]
            st.success(
                f"🏆 Mejor F1-Score: `{mejor['target']}` ({mejor.get('model_type', '?')}) "
                f"— {mejor['metrics']['f1_score']:.2%}"
            )
            _COLS_PCT = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            df_cmp = pd.DataFrame([
                {
                    "Target": r["target"],
                    "Algoritmo": r.get("model_type", "?"),
                    "Accuracy": round((r["metrics"].get("accuracy") or 0) * 100, 2),
                    "Precision": round((r["metrics"].get("precision") or 0) * 100, 2),
                    "Recall": round((r["metrics"].get("recall") or 0) * 100, 2),
                    "F1-Score": round((r["metrics"].get("f1_score") or 0) * 100, 2),
                    "ROC-AUC": round((r["metrics"].get("roc_auc") or 0) * 100, 2),
                }
                for r in resultados
            ])
            st.dataframe(
                df_cmp, use_container_width=True, hide_index=True,
                column_config={
                    col: st.column_config.ProgressColumn(
                        col, format="%.2f%%", min_value=0.0, max_value=100.0,
                    )
                    for col in _COLS_PCT
                },
            )
            st.markdown("**🔎 Detalle por modelo** (mejor primero)")
            for r in resultados:
                with st.expander(
                    f"{r['target']} · {r.get('model_type', '?')} — "
                    f"F1 {r['metrics']['f1_score']:.2%}"
                ):
                    _render_evaluacion_amigable(r, con_expanders=False)

        def _render_inventario_amigable(filas: list) -> None:
            """Inventario de `list` como tabla legible."""
            if not filas:
                st.info("No hay modelos entrenados todavía (ni producción ni candidatos).")
                return
            _ESTADOS = {"en uso": "✅ En uso (producción)", "promovido": "⬆️ Promovido"}
            df_inv = pd.DataFrame([
                {
                    "Target": f.get("target", "?"),
                    "Algoritmo": f.get("model_type", "?"),
                    "Estado": _ESTADOS.get(f.get("estado", ""), "🕓 Candidato"),
                    "Nombre": f.get("nombre") or "—",
                    "Creado": (f.get("created_at") or "—")[:19].replace("T", " "),
                }
                for f in filas
            ])
            st.dataframe(df_inv, use_container_width=True, hide_index=True)
            st.caption(f"{len(filas)} modelo(s) disponibles. Usa `evaluate` para ver "
                       "las métricas completas de cualquiera de ellos.")

        comando_cli = st.selectbox(
            "Comando", ["evaluate", "list", "compare"], key="consola_cli_comando",
            help="evaluate: métricas de un modelo puntual · list: inventario de producción "
                 "+ candidatos · compare: ranking por F1-Score de todos los modelos.",
        )

        vista_cli = st.radio(
            "Visualización",
            ["📊 Amigable (barras de progreso y porcentajes)", "🖥️ Consola (texto crudo)"],
            horizontal=True, key="consola_cli_vista",
            help="La vista amigable interpreta la salida JSON del CLI y muestra todos "
                 "los parámetros de forma visual; la vista consola muestra el texto "
                 "tal cual lo imprime el script.",
        )
        vista_amigable = vista_cli.startswith("📊")

        cli_args = [comando_cli]

        if comando_cli == "evaluate":
            opciones_target = ["production"] + [f"candidate:{c['candidate_id']}" for c in candidatos]
            target_cli = st.selectbox("Target", opciones_target, key="consola_cli_target")
            col_cli1, col_cli2, col_cli3 = st.columns(3)
            with col_cli1:
                top_features_cli = st.number_input(
                    "Top features", min_value=1, max_value=50, value=15, key="consola_cli_top",
                )
            cli_args += ["--target", target_cli, "--top-features", str(int(top_features_cli))]
            # Flags de formato de texto: solo tienen sentido en la vista consola
            # (la vista amigable ya muestra todo, incluido el detalle por clase).
            if not vista_amigable:
                with col_cli2:
                    if st.checkbox("--report", key="consola_cli_report",
                                   help="classification_report completo"):
                        cli_args.append("--report")
                with col_cli3:
                    if st.checkbox("--json", key="consola_cli_json"):
                        cli_args.append("--json")
        elif comando_cli == "compare":
            if not vista_amigable and st.checkbox(
                "--json (detalle completo en vez de la tabla)", key="consola_cli_json_cmp",
            ):
                cli_args.append("--json")

        if st.button("▶️ Ejecutar", type="primary", key="consola_cli_ejecutar"):
            script_path = Path(__file__).resolve().parent.parent.parent / "scripts" / "model_metrics_cli.py"
            # La vista amigable siempre pide JSON al CLI para poder interpretarlo.
            args_exec = list(cli_args)
            if vista_amigable and "--json" not in args_exec:
                args_exec.append("--json")
            comando_completo = [sys.executable, str(script_path)] + args_exec
            with st.spinner("Ejecutando…"):
                try:
                    # encoding/env UTF-8 explícitos: en Windows (dashboard corriendo
                    # fuera de Docker) la consola hija hereda cp1252 y los emojis/
                    # acentos del CLI romperían con UnicodeEncode/DecodeError.
                    resultado_cli = subprocess.run(
                        comando_completo,
                        capture_output=True, text=True, timeout=120,
                        cwd=str(script_path.parent.parent),
                        encoding="utf-8", errors="replace",
                        # LOGURU_LEVEL=WARNING: sin los INFO de loguru (van a stderr
                        # y ensuciaban la salida de la consola embebida).
                        env={**os.environ, "PYTHONIOENCODING": "utf-8",
                             "PYTHONUTF8": "1", "LOGURU_LEVEL": "WARNING"},
                    )
                    st.session_state["consola_cli_salida"] = {
                        "comando": " ".join(args_exec),
                        "cmd": comando_cli,
                        "amigable": vista_amigable,
                        "stdout": resultado_cli.stdout,
                        "stderr": resultado_cli.stderr,
                        "returncode": resultado_cli.returncode,
                    }
                except FileNotFoundError:
                    st.error(
                        f"No se encontró el script en `{script_path}`. ¿El contenedor del "
                        "dashboard incluye la carpeta `scripts/`?"
                    )
                except subprocess.TimeoutExpired:
                    st.error("⏰ El comando tardó más de 2 minutos.")

        salida_cli = st.session_state.get("consola_cli_salida")
        if salida_cli:
            st.caption(f"$ python scripts/model_metrics_cli.py {salida_cli['comando']}")

            # ── Vista amigable: interpreta el JSON del CLI ────────────────────
            datos_cli = None
            if salida_cli.get("amigable") and salida_cli["returncode"] == 0:
                try:
                    datos_cli = json.loads(salida_cli["stdout"])
                except (ValueError, TypeError):
                    datos_cli = None  # cae a la vista de texto crudo

            if datos_cli is not None:
                cmd_ejecutado = salida_cli.get("cmd")
                if cmd_ejecutado == "evaluate":
                    _render_evaluacion_amigable(datos_cli)
                elif cmd_ejecutado == "compare":
                    _render_comparacion_amigable(datos_cli)
                else:  # list
                    _render_inventario_amigable(datos_cli)
            else:
                if salida_cli.get("amigable") and salida_cli["returncode"] == 0:
                    st.info("No se pudo interpretar la salida del CLI como JSON; "
                            "mostrando el texto crudo.")
                clase_extra = "" if salida_cli["returncode"] == 0 else " cerezo-consola-error"
                texto_consola = salida_cli["stdout"] or ""
                if salida_cli["stderr"]:
                    texto_consola += f"\n--- stderr ---\n{salida_cli['stderr']}"
                texto_consola_html = html.escape(texto_consola) or "(sin salida)"
                st.markdown(
                    f"""
                    <style>
                    .cerezo-consola {{
                        background:#0b1220; color:#c9d8ff; border:1px solid rgba(100,150,255,0.25);
                        border-radius:8px; padding:14px 16px;
                        font-family:'Courier New', ui-monospace, monospace; font-size:0.82rem;
                        max-height:420px; overflow-y:auto; white-space:pre-wrap; word-break:break-word;
                    }}
                    .cerezo-consola-error {{ border-color:rgba(255,90,90,0.6); }}
                    </style>
                    <pre class="cerezo-consola{clase_extra}">{texto_consola_html}</pre>
                    """,
                    unsafe_allow_html=True,
                )
            if salida_cli["returncode"] != 0:
                st.error(f"El comando terminó con código de salida {salida_cli['returncode']}.")

    # --- Historial de candidatos (todos los algoritmos) ---
    st.markdown("---")
    st.markdown("### 📋 Checkpoints candidatos generados")

    if not candidatos:
        st.info("Todavía no has generado ningún checkpoint candidato.")
    else:
        algoritmos_presentes = sorted({c.get("model_type", "random_forest") for c in candidatos})
        filtro_algoritmo = st.multiselect(
            "Filtrar por algoritmo", options=algoritmos_presentes, default=[],
            help="Vacío = mostrar todos los algoritmos.",
        )
        candidatos_filtrados = (
            [c for c in candidatos if c.get("model_type", "random_forest") in filtro_algoritmo]
            if filtro_algoritmo else candidatos
        )

        for c in candidatos_filtrados:
            hp = c["hyperparams"]
            algoritmo_label = {"random_forest": "Random Forest", "xgboost": "XGBoost"}.get(
                c.get("model_type", "random_forest"), c.get("model_type", "random_forest")
            )
            f1_val = c["metrics"].get("f1_score")
            f1_label = f"F1={f1_val:.3f}" if f1_val is not None else "F1=N/A"
            etiqueta_origen = "📥 " if c.get("importado") else ""
            label = (
                f"{'✅ ' if c.get('promoted') else ''}{etiqueta_origen}[{algoritmo_label}] {c['nombre']} — "
                f"{f1_label} · "
                f"{hp.get('n_estimators', '?')} árboles · {c['created_at'][:19].replace('T', ' ')}"
            )
            with st.expander(label):
                if c.get("importado"):
                    st.caption(f"📥 Importado desde `{c.get('origen_archivo', '?')}`")
                if c["metrics"].get("f1_score") is not None:
                    col_a, col_b, col_c, col_d = st.columns(4)
                    col_a.metric("Accuracy", f"{c['metrics']['accuracy']:.1%}")
                    col_b.metric("F1-Score", f"{c['metrics']['f1_score']:.1%}")
                    roc_auc_c = c["metrics"].get("roc_auc")
                    col_c.metric("ROC-AUC", f"{roc_auc_c:.3f}" if roc_auc_c is not None else "N/A")
                    col_d.metric("Tiempo", f"{c['elapsed_s']}s")
                else:
                    st.info(f"Sin métricas: {c['metrics'].get('error', 'no calculadas.')}")
                st.json(hp, expanded=False)
                if not c.get("promoted"):
                    if st.button(f"⬆️ Promover a producción", key=f"promote_{c['candidate_id']}"):
                        try:
                            promote_resp = httpx.post(
                                f"{API_URL}/modelo/promover/{c['candidate_id']}",
                                headers=API_HEADERS, timeout=15.0,
                            )
                            if promote_resp.status_code == 200:
                                st.success("✅ Promovido. Refresca la página para actualizar la lista.")
                            else:
                                st.error(f"Error: {promote_resp.text}")
                        except Exception as exc:
                            st.error(f"Error: {exc}")
                else:
                    st.success("✅ Actualmente en producción")

# --- Footer institucional ---
with st.container(key="inst_footer"):
    _ft_col2, _ft_col3 = st.columns([1.6, 7.4])
    with _ft_col2:
        st.markdown(_CEN_IMG_TAG, unsafe_allow_html=True)
    with _ft_col3:
        st.markdown(
            "<div class='footer-text'>"
            "<strong>Sistema de Detección de Cerezos Satelital &nbsp;·&nbsp; v0.1.0</strong>"
            "<span>Desarrollado por el Departamento de Data Science &nbsp;—&nbsp; "
            "Centro Espacial Nacional (CEN) &nbsp;·&nbsp; Fuerza Aérea de Chile</span>"
            "<span class='powered'>Sentinel-2 L2A &nbsp;·&nbsp; Microsoft Planetary Computer "
            "&nbsp;·&nbsp; scikit-learn</span>"
            "</div>",
            unsafe_allow_html=True,
        )
