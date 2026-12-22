"""Read-only structural and numerical audit for the spectral source CSV files.

The script never rewrites source data. It emits a compact JSON summary with
checksums and data-quality indicators for reproducible research provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
LIBRARY_DIR = ROOT / "Biblioteca Espectral"
SOURCES = {
    "colombia": LIBRARY_DIR / "db_aver_norm.csv",
    "matros_2023": LIBRARY_DIR / "SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value: str) -> float:
    """Parse dot-decimal or comma-decimal values without changing source text."""
    text = value.strip()
    if not text:
        raise ValueError("empty")
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    return float(text)


def wavelength(header: str) -> float:
    text = header.strip().lower().removesuffix("nm")
    return number(text)


def parse_source(name: str, path: Path) -> dict[str, Any]:
    metadata_fields = {
        "colombia": ["date", "variety", "plant_id", "leaf_location"],
        "matros_2023": ["Genotype", "Plant", "Leaf", "Soil", "Gender"],
    }[name]
    metadata_counts = {field: Counter() for field in metadata_fields}
    group_counts: Counter[tuple[str, ...]] = Counter()
    key_counts: Counter[tuple[str, ...]] = Counter()
    spectrum_hashes: Counter[str] = Counter()
    value_count = missing_count = invalid_count = nonfinite_count = 0
    below_zero = above_one = zero_count = 0
    minimum = math.inf
    maximum = -math.inf
    total = 0.0
    row_count = malformed_rows = 0
    wavelengths: list[float] = []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        header = next(reader)
        metadata_positions = {field: header.index(field) for field in metadata_fields}
        spectral_positions = [
            index for index, field in enumerate(header)
            if index not in metadata_positions.values()
        ]
        for index in spectral_positions:
            wavelengths.append(wavelength(header[index]))

        for row in reader:
            row_count += 1
            if len(row) != len(header):
                malformed_rows += 1
                continue

            metadata = {field: row[pos].strip() for field, pos in metadata_positions.items()}
            for field, value in metadata.items():
                metadata_counts[field][value or "<empty>"] += 1

            if name == "colombia":
                group = (metadata["variety"], metadata["plant_id"])
                key = tuple(metadata[field] for field in metadata_fields)
            else:
                # Plant labels repeat across the two soil cohorts; include soil
                # to keep separate experimental plants from being merged.
                group = (metadata["Genotype"], metadata["Soil"], metadata["Plant"])
                key = tuple(metadata[field] for field in metadata_fields)
            group_counts[group] += 1
            key_counts[key] += 1

            raw_spectrum = (row[index] for index in spectral_positions)
            raw_tokens = list(raw_spectrum)
            spectrum_hashes[hashlib.sha256("\x1f".join(raw_tokens).encode("utf-8")).hexdigest()] += 1
            for raw in raw_tokens:
                if not raw.strip():
                    missing_count += 1
                    continue
                try:
                    value = number(raw)
                except ValueError:
                    invalid_count += 1
                    continue
                if not math.isfinite(value):
                    nonfinite_count += 1
                    continue
                value_count += 1
                total += value
                minimum = min(minimum, value)
                maximum = max(maximum, value)
                below_zero += value < 0
                above_one += value > 1
                zero_count += value == 0

    steps = [right - left for left, right in zip(wavelengths, wavelengths[1:])]
    sorted_sizes = sorted(group_counts.values())
    return {
        "file": path.relative_to(ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "delimiter": ";",
        "decimal_convention": "comma" if name == "colombia" else "dot",
        "rows": row_count,
        "columns": len(header),
        "metadata_fields": metadata_fields,
        "spectral_columns": len(wavelengths),
        "wavelength_nm": {
            "minimum": min(wavelengths),
            "maximum": max(wavelengths),
            "strictly_increasing": all(b > a for a, b in zip(wavelengths, wavelengths[1:])),
            "unique_count": len(set(wavelengths)),
            "step_min_nm": min(steps),
            "step_median_nm": statistics.median(steps),
            "step_max_nm": max(steps),
        },
        "value_cells": value_count,
        "missing_cells": missing_count,
        "invalid_numeric_cells": invalid_count,
        "nonfinite_cells": nonfinite_count,
        "value_range": [minimum, maximum] if value_count else None,
        "value_mean": total / value_count if value_count else None,
        "values_below_zero": below_zero,
        "values_above_one": above_one,
        "zero_values": zero_count,
        "malformed_rows": malformed_rows,
        "groups": {
            "group_fields": ["variety", "plant_id"] if name == "colombia" else ["Genotype", "Soil", "Plant"],
            "unique_groups": len(group_counts),
            "rows_per_group_min": min(sorted_sizes) if sorted_sizes else None,
            "rows_per_group_median": statistics.median(sorted_sizes) if sorted_sizes else None,
            "rows_per_group_max": max(sorted_sizes) if sorted_sizes else None,
        },
        "metadata_value_counts": {
            field: dict(sorted(counts.items())) for field, counts in metadata_counts.items()
        },
        "duplicate_composite_keys": sum(count - 1 for count in key_counts.values() if count > 1),
        "duplicate_spectral_rows": sum(count - 1 for count in spectrum_hashes.values() if count > 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    result = {
        "audit_date": "2026-12-13",
        "method": "Read-only CSV scan; source bytes are hashed and never rewritten.",
        "sources": {name: parse_source(name, path) for name, path in SOURCES.items()},
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
