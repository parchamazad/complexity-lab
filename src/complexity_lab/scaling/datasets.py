"""Loading real data for scaling-law analysis.

The lab deliberately bundles **no** "real-world" tables for Zipf's law,
Kleiber's law or urban scaling. Earlier versions shipped numbers typed
from memory; fitting a law to invented numbers confirms nothing, so they
were removed. To test a scaling law, bring measurements and load them:

    x, y = load_csv("cities.csv", x_col="rank", y_col="population")
    amplitude, beta, r2 = power_law_fit(x, y)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_csv(path: str | Path, x_col: str, y_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Read two numeric columns from a CSV file with a header row.

    Rows where either value is empty or non-numeric are skipped; rows
    with a non-positive value are skipped too, since power-law fitting
    works on log axes.
    """
    xs: list[float] = []
    ys: list[float] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or x_col not in reader.fieldnames or y_col not in reader.fieldnames:
            raise ValueError(f"columns {x_col!r} and {y_col!r} must exist in the CSV header")
        for row in reader:
            try:
                x, y = float(row[x_col]), float(row[y_col])
            except (TypeError, ValueError):
                continue
            if np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0:
                xs.append(x)
                ys.append(y)
    if not xs:
        raise ValueError(f"no usable rows in {path}")
    return np.array(xs), np.array(ys)
