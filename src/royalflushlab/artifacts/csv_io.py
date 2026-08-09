"""Generic uncompressed CSV writer used by every artifact file.

Every file produced here uses UTF-8 without a BOM, comma separators, `\n`
line endings, one header row, and an empty field for an unavailable scalar
value (``None`` serializes to an empty string), per the design doc's CSV
conventions.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            missing = set(row) - set(fieldnames)
            if missing:
                raise ValueError(f"Row has field(s) {missing} not in fieldnames for {path}.")
            writer.writerow(row)


def json_field(value: Any) -> str:
    """Serialize a value for a JSON-in-CSV field with stable key order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
