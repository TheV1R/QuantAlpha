"""Market-data loading and standardization utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quantalpha.data.validators import validate_market_data
from quantalpha.utils.exceptions import DataLoadingError


COLUMN_ALIASES = {
    "date": "date",
    "datetime": "date",
    "timestamp": "date",
    "ticker": "symbol",
    "symbol": "symbol",
    "instrument": "symbol",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "vol": "volume",
}


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize external column names to QuantAlpha conventions."""

    normalized_df = df.copy()

    rename_map = {}

    for column in normalized_df.columns:
        normalized_name = str(column).strip().lower()

        if normalized_name in COLUMN_ALIASES:
            rename_map[column] = COLUMN_ALIASES[normalized_name]

    return normalized_df.rename(columns=rename_map)


def standardize_market_data(df: pd.DataFrame) -> pd.DataFrame:
    """Convert market data into QuantAlpha's canonical representation."""

    standardized_df = normalize_column_names(df)

    if "date" in standardized_df.columns:
        standardized_df["date"] = pd.to_datetime(
            standardized_df["date"],
            errors="raise",
        )

    if "symbol" in standardized_df.columns:
        standardized_df["symbol"] = (
            standardized_df["symbol"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

    if {"date", "symbol"}.issubset(standardized_df.columns):
        standardized_df = standardized_df.sort_values(
            by=["symbol", "date"]
        )

    return standardized_df.reset_index(drop=True)


def load_csv(
    path: str | Path,
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """Load and standardize market data from a CSV file."""

    file_path = Path(path)

    if not file_path.exists():
        raise DataLoadingError(
            f"CSV file does not exist: {file_path}"
        )

    try:
        df = pd.read_csv(file_path)

    except Exception as exc:
        raise DataLoadingError(
            f"Failed to read CSV file: {file_path}"
        ) from exc

    df = standardize_market_data(df)

    if validate:
        validate_market_data(df)

    return df


def load_parquet(
    path: str | Path,
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """Load and standardize market data from a Parquet file."""

    file_path = Path(path)

    if not file_path.exists():
        raise DataLoadingError(
            f"Parquet file does not exist: {file_path}"
        )

    try:
        df = pd.read_parquet(file_path)

    except Exception as exc:
        raise DataLoadingError(
            f"Failed to read Parquet file: {file_path}"
        ) from exc

    df = standardize_market_data(df)

    if validate:
        validate_market_data(df)

    return df