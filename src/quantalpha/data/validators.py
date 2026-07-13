"""Validation utilities for QuantAlpha market data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantalpha.utils.exceptions import (
    DataValidationError,
    DuplicateObservationError,
    EmptyDataError,
    InvalidDataTypeError,
    MissingColumnError,
    MissingValueError,
)


REQUIRED_COLUMNS = {
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
}


PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]


NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
]


@dataclass(frozen=True)
class ValidationReport:
    """Summary of market-data validation results."""

    row_count: int
    symbol_count: int
    missing_value_count: int
    duplicate_observation_count: int
    invalid_price_count: int
    invalid_ohlc_count: int
    negative_volume_count: int
    is_valid: bool


def validate_not_empty(df: pd.DataFrame) -> None:
    """Ensure the market dataset is not empty."""

    if df.empty:
        raise EmptyDataError(
            "Market data is empty."
        )


def validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure all required market-data columns are present."""

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise MissingColumnError(
            f"Missing required columns: {sorted(missing_columns)}"
        )


def validate_data_types(df: pd.DataFrame) -> None:
    """Ensure date and numeric columns have valid data types."""

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise InvalidDataTypeError(
            "Column 'date' must have a datetime dtype."
        )

    invalid_numeric_columns = [
        column
        for column in NUMERIC_COLUMNS
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if invalid_numeric_columns:
        raise InvalidDataTypeError(
            "Non-numeric market-data columns found: "
            f"{invalid_numeric_columns}"
        )


def validate_missing_values(df: pd.DataFrame) -> None:
    """Ensure required market-data fields contain no missing values."""

    missing_counts = df[list(REQUIRED_COLUMNS)].isna().sum()

    columns_with_missing_values = (
        missing_counts[missing_counts > 0]
        .to_dict()
    )

    if columns_with_missing_values:
        raise MissingValueError(
            "Missing values found in required columns: "
            f"{columns_with_missing_values}"
        )


def validate_unique_observations(df: pd.DataFrame) -> None:
    """Ensure each date-symbol pair identifies one observation."""

    duplicate_mask = df.duplicated(
        subset=["date", "symbol"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicate_count = int(duplicate_mask.sum())

        raise DuplicateObservationError(
            f"Found {duplicate_count} rows belonging to duplicate "
            "date-symbol observations."
        )


def validate_positive_prices(df: pd.DataFrame) -> None:
    """Ensure all OHLC prices are strictly positive."""

    invalid_mask = (
        df[PRICE_COLUMNS] <= 0
    ).any(axis=1)

    if invalid_mask.any():
        invalid_count = int(invalid_mask.sum())

        raise DataValidationError(
            f"Found {invalid_count} rows containing non-positive prices."
        )


def validate_ohlc_consistency(df: pd.DataFrame) -> None:
    """Ensure OHLC values are logically consistent."""

    invalid_high = (
        (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["high"] < df["low"])
    )

    invalid_low = (
        (df["low"] > df["open"])
        | (df["low"] > df["close"])
        | (df["low"] > df["high"])
    )

    invalid_mask = invalid_high | invalid_low

    if invalid_mask.any():
        invalid_count = int(invalid_mask.sum())

        raise DataValidationError(
            f"Found {invalid_count} rows with inconsistent OHLC values."
        )


def validate_volume(df: pd.DataFrame) -> None:
    """Ensure volume values are non-negative."""

    invalid_mask = df["volume"] < 0

    if invalid_mask.any():
        invalid_count = int(invalid_mask.sum())

        raise DataValidationError(
            f"Found {invalid_count} rows with negative volume."
        )


def validate_market_data(df: pd.DataFrame) -> None:
    """Run the complete strict market-data validation suite."""

    validate_not_empty(df)
    validate_required_columns(df)
    validate_data_types(df)
    validate_missing_values(df)
    validate_unique_observations(df)
    validate_positive_prices(df)
    validate_ohlc_consistency(df)
    validate_volume(df)


def generate_validation_report(
    df: pd.DataFrame,
) -> ValidationReport:
    """Generate a non-raising summary of market-data quality."""

    if df.empty:
        return ValidationReport(
            row_count=0,
            symbol_count=0,
            missing_value_count=0,
            duplicate_observation_count=0,
            invalid_price_count=0,
            invalid_ohlc_count=0,
            negative_volume_count=0,
            is_valid=False,
        )

    validate_required_columns(df)

    missing_value_count = int(
        df[list(REQUIRED_COLUMNS)]
        .isna()
        .sum()
        .sum()
    )

    duplicate_observation_count = int(
        df.duplicated(
            subset=["date", "symbol"],
            keep=False,
        ).sum()
    )

    invalid_price_mask = (
        df[PRICE_COLUMNS] <= 0
    ).any(axis=1)

    invalid_price_count = int(
        invalid_price_mask.sum()
    )

    invalid_high = (
        (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["high"] < df["low"])
    )

    invalid_low = (
        (df["low"] > df["open"])
        | (df["low"] > df["close"])
        | (df["low"] > df["high"])
    )

    invalid_ohlc_count = int(
        (invalid_high | invalid_low).sum()
    )

    negative_volume_count = int(
        (df["volume"] < 0).sum()
    )

    symbol_count = int(
        df["symbol"].nunique()
    )

    is_valid = all(
        count == 0
        for count in [
            missing_value_count,
            duplicate_observation_count,
            invalid_price_count,
            invalid_ohlc_count,
            negative_volume_count,
        ]
    )

    return ValidationReport(
        row_count=len(df),
        symbol_count=symbol_count,
        missing_value_count=missing_value_count,
        duplicate_observation_count=duplicate_observation_count,
        invalid_price_count=invalid_price_count,
        invalid_ohlc_count=invalid_ohlc_count,
        negative_volume_count=negative_volume_count,
        is_valid=is_valid,
    )
    