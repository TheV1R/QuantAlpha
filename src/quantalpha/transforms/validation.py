"""Validation utilities for QuantAlpha factor transforms."""

from __future__ import annotations

import pandas as pd


REQUIRED_FACTOR_COLUMNS = {
    "date",
    "symbol",
    "factor_name",
    "factor_value",
}


def validate_factor_panel(
    df: pd.DataFrame,
) -> None:
    """
    Validate the canonical factor-panel structure.

    Parameters
    ----------
    df : pandas.DataFrame
        Factor panel to validate.

    Raises
    ------
    ValueError
        If the panel is empty, missing required columns, contains
        duplicate factor observations, or has non-numeric values.
    """

    if df.empty:
        raise ValueError(
            "Factor panel cannot be empty."
        )

    missing_columns = (
        REQUIRED_FACTOR_COLUMNS - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Factor panel is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if not pd.api.types.is_numeric_dtype(
        df["factor_value"]
    ):
        raise TypeError(
            "factor_value must have a numeric dtype."
        )

    duplicate_mask = df.duplicated(
        subset=[
            "date",
            "symbol",
            "factor_name",
        ],
        keep=False,
    )

    if duplicate_mask.any():
        duplicate_count = int(
            duplicate_mask.sum()
        )

        raise ValueError(
            f"Found {duplicate_count} rows belonging to "
            "duplicate factor observations."
        )