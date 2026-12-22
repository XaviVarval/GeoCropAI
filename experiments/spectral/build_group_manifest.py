"""Build a read-only, source-bound manifest of biological plant groups.

This P2 preparation deliberately assigns no train/validation/test split.
The original spectra and their native wavelength grids remain in the CSVs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from audit_libraries import ROOT, SOURCES, sha256_file


GROUP_FIELDS = {
    "colombia": ("variety", "plant_id"),
    "matros_2023": ("Genotype", "Soil", "Plant"),
}
SCHEMA_VERSION = "0.1.0"


def build_group_manifest(sources: dict[str, Path], audit: dict) -> dict:
    """Verify unchanged inputs and enumerate groups without changing measurements."""
    result = {"schema_version": SCHEMA_VERSION, "split_status": "unassigned", "sources": {}}
    for source_id, path in sources.items():
        if source_id not in GROUP_FIELDS or source_id not in audit["sources"]:
            raise ValueError(f"Unknown or unaudited source: {source_id}")
        expected = audit["sources"][source_id]
        actual_hash = sha256_file(path)
        if actual_hash != expected["sha256"]:
            raise ValueError(f"Source bytes changed since audit: {source_id}")

        fields = GROUP_FIELDS[source_id]
        groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            if reader.fieldnames is None or any(field not in reader.fieldnames for field in fields):
                raise ValueError(f"Missing grouping fields: {source_id}")
            if len(reader.fieldnames) != expected["columns"]:
                raise ValueError(f"Column count differs from audit: {source_id}")
            for row_number, row in enumerate(reader, start=1):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed row {row_number}: {source_id}")
                key = tuple(row[field].strip() for field in fields)
                if any(not value for value in key):
                    raise ValueError(f"Empty group key at row {row_number}: {source_id}")
                groups[key].append(row_number)

        row_count = sum(len(rows) for rows in groups.values())
        if row_count != expected["rows"] or len(groups) != expected["groups"]["unique_groups"]:
            raise ValueError(f"Rows or biological groups differ from audit: {source_id}")

        entries = []
        for key, rows in sorted(groups.items()):
            canonical_key = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
            group_hash = hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()[:20]
            entries.append({
                "plant_group_id": f"{source_id}:{group_hash}",
                "group_values": dict(zip(fields, key, strict=True)),
                "source_row_numbers": rows,
                "measurement_count": len(rows),
            })
        result["sources"][source_id] = {
            "source_sha256": actual_hash,
            "group_fields": list(fields),
            "measurement_count": row_count,
            "plant_group_count": len(entries),
            "groups": entries,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "experiments/spectral/audit-results/library_audit_2026-12-13.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/spectral/audit-results/plant_groups_v0.json")
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    manifest = build_group_manifest(SOURCES, audit)
    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Output already exists with different content: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(f"Wrote {args.output}: " + ", ".join(
        f"{name}={data['plant_group_count']} groups/{data['measurement_count']} measurements"
        for name, data in manifest["sources"].items()
    ))


if __name__ == "__main__":
    main()
