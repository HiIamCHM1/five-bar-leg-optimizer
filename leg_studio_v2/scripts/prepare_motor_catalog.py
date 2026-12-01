"""Normalize the V1 catalog without changing its source data."""

from __future__ import annotations

import csv
from pathlib import Path


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    source = repository / "data" / "motor_catalog.csv"
    destination = Path(__file__).resolve().parents[1] / "data" / "motor_catalog.csv"
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
        source_fields = list(rows[0])
    fields = source_fields + ["kv", "diameter_mm", "size_mm"]
    for row in rows:
        row["kv"] = row.get("kv_rpm_per_v") or ""
        width = row.get("width_mm", "")
        height = row.get("height_mm", "")
        depth = row.get("depth_mm", "")
        row["diameter_mm"] = width if width and width == height else ""
        dimensions = [value for value in (width, height, depth) if value]
        row["size_mm"] = " x ".join(dimensions) + (" mm" if dimensions else "N/A")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} motors to {destination}")


if __name__ == "__main__":
    main()
