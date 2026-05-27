"""
Load movie data from CSV for genre prediction.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_movies(
    csv_path: str | Path,
    text_column: str = "plot",
    label_column: str = "genre",
) -> tuple[list[str], list[str]]:
    """
    Load texts and labels from a CSV file.

    Expected columns (configurable):
    - text_column: plot or overview text
    - label_column: single genre per row (multi-class setup)

    Returns:
        texts: list of raw strings (preprocessing happens in the pipeline)
        labels: list of genre strings
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path.resolve()}")

    df = pd.read_csv(path)
    missing = {text_column, label_column} - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV must contain columns {text_column!r} and {label_column!r}. "
            f"Missing: {sorted(missing)}. Found: {list(df.columns)}"
        )

    df = df[[text_column, label_column]].dropna()
    texts = df[text_column].astype(str).tolist()
    labels = df[label_column].astype(str).tolist()
    return texts, labels
