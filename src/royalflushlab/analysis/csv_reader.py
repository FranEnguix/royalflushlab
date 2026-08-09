"""Shared, explicit-dtype CSV reading helpers for the analysis package."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_csv(path: Path, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    """Read one artifact CSV, or return an empty frame if it does not exist.

    ``local``/``centralized`` runs, for example, never write
    ``coalition/coalitions.csv``, so callers must tolerate a missing file.
    """
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=dtype, keep_default_na=True, na_values=[""])
