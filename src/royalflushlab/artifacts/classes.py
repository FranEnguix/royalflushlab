"""`classes.csv`: maps numeric class IDs to human-readable dataset labels."""

from __future__ import annotations

from pathlib import Path

from royalflushlab.artifacts.csv_io import write_csv
from royalflushlab.data.base import ClassInfo

FIELDNAMES = ["class_id", "class_label"]


def write_classes_csv(path: Path, classes: tuple[ClassInfo, ...]) -> None:
    rows = [{"class_id": c.class_id, "class_label": c.class_label} for c in classes]
    write_csv(path, FIELDNAMES, rows)
