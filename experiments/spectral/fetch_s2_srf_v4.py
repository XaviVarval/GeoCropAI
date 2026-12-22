"""Fetch the official Sentinel-2 v4 SRF for exploratory work; never replace bytes."""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[2]
BASE = "https://sentiwiki.copernicus.eu"
page = requests.get(BASE + "/web/document-library", timeout=30)
page.raise_for_status()
match = re.search(r'href="([^"]+Sentinel-2%20Spectral%20Response%20Functions%202024[^"]+\.xlsx[^"]*)', page.text)
if match is None:
    raise RuntimeError("Official v4 SRF link not found")
url = BASE + html.unescape(match.group(1))
response = requests.get(url, timeout=60)
response.raise_for_status()
if not response.content.startswith(b"PK"):
    raise RuntimeError("Expected an XLSX file")
target = ROOT / "experiments/spectral/srf_sources/sentinel2_srf_v4_2024.xlsx"
target.parent.mkdir(parents=True, exist_ok=True)
if target.exists() and target.read_bytes() != response.content:
    raise RuntimeError(f"Existing file differs: {target}")
if not target.exists():
    target.write_bytes(response.content)
print(f"url={url}\nbytes={len(response.content)}\nsha256={hashlib.sha256(response.content).hexdigest()}")
