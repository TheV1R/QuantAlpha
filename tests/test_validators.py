"""Tests for the QuantAlpha market-data validation engine."""

import pandas as pd
import pytest

from quantalpha.data.validators import (
    generate_validation_report,
    validate_market_data,
)

from quantalpha.utils.exceptions import (
    DataValidationError,
    DuplicateObservationError,
    EmptyDataError,
    InvalidDataTypeError,
    MissingColumnError,
    MissingValueError,
)


@pytest.fixture
def valid_market_data():
    """Create a small valid multi-asset market dataset."""

    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-02",
                ]
            ),
            "symbol": [
                "AAA",
                "BBB",
                "AAA",
                "BBB",
            ],
            "open": [
                100.0,
                200.0,
                103.0,
                201.0,
            ],
            "high": [
                105.0,
                205.0,
                108.0,
                203.0,
            ],
            "low": [
                99.0,
                195.0,
                102.0,
                198.0,
            ],
            "close": [
                103.0,
                201.0,
                107.0,
                199.0,
            ],
            "volume": [
                100000,
                200000,
                120000,
                180000,
            ],
        }
    )


# ============================================================
# VALID DATA TEST
# ============================================================


def test_valid_market_data_passes(valid_market_data):
    """Valid market data should pass without raising an exception."""

    validate_market_data(valid_market_data)


# ============================================================
# SCHEMA TESTS
# ============================================================


def test_missing_column_raises_error(valid_market_data):
    """Missing required columns should raise MissingColumnError."""

    invalid_data = valid_market_data.drop(
        columns=["volume"]
    )

    with pytest.raises(MissingColumnError):
        validate_market_data(invalid_data)


def test_empty_data_raises_error():
    """An empty DataFrame should raise EmptyDataError."""

    empty_data = pd.DataFrame()

    with pytest.raises(EmptyDataError):
        validate_market_data(empty_data)


# ============================================================
# DATA TYPE TESTS
# ============================================================


def test_invalid_date_dtype_raises_error(valid_market_data):
    """Date values stored as strings should fail strict validation."""

    invalid_data = valid_market_data.copy()

    invalid_data["date"] = (
        invalid_data["date"].astype(str)
    )

    with pytest.raises(InvalidDataTypeError):
        validate_market_data(invalid_data)


def test_non_numeric_price_raises_error(valid_market_data):
    """Non-numeric price columns should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data["close"] = (
        invalid_data["close"].astype(str)
    )

    with pytest.raises(InvalidDataTypeError):
        validate_market_data(invalid_data)


# ============================================================
# MISSING VALUE TEST
# ============================================================


def test_missing_value_raises_error(valid_market_data):
    """Missing values in required columns should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "close"] = None

    with pytest.raises(MissingValueError):
        validate_market_data(invalid_data)


# ============================================================
# DUPLICATE OBSERVATION TEST
# ============================================================


def test_duplicate_observation_raises_error(
    valid_market_data,
):
    """Duplicate date-symbol observations should fail validation."""

    duplicate_row = valid_market_data.iloc[[0]]

    invalid_data = pd.concat(
        [
            valid_market_data,
            duplicate_row,
        ],
        ignore_index=True,
    )

    with pytest.raises(DuplicateObservationError):
        validate_market_data(invalid_data)


# ============================================================
# PRICE VALIDATION TESTS
# ============================================================


def test_zero_price_raises_error(valid_market_data):
    """Zero prices should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "close"] = 0.0

    with pytest.raises(DataValidationError):
        validate_market_data(invalid_data)


def test_negative_price_raises_error(valid_market_data):
    """Negative prices should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "close"] = -10.0

    with pytest.raises(DataValidationError):
        validate_market_data(invalid_data)


# ============================================================
# VOLUME VALIDATION TEST
# ============================================================


def test_negative_volume_raises_error(valid_market_data):
    """Negative volume should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "volume"] = -100

    with pytest.raises(DataValidationError):
        validate_market_data(invalid_data)


# ============================================================
# OHLC CONSISTENCY TESTS
# ============================================================


def test_invalid_high_raises_error(valid_market_data):
    """High below open/close should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "high"] = 90.0

    with pytest.raises(DataValidationError):
        validate_market_data(invalid_data)


def test_invalid_low_raises_error(valid_market_data):
    """Low above open/close should fail validation."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "low"] = 110.0

    with pytest.raises(DataValidationError):
        validate_market_data(invalid_data)


# ============================================================
# VALIDATION REPORT TESTS
# ============================================================


def test_valid_report(valid_market_data):
    """A valid dataset should produce a valid report."""

    report = generate_validation_report(
        valid_market_data
    )

    assert report.row_count == 4
    assert report.symbol_count == 2

    assert report.missing_value_count == 0

    assert (
        report.duplicate_observation_count == 0
    )

    assert report.invalid_price_count == 0
    assert report.invalid_ohlc_count == 0
    assert report.negative_volume_count == 0

    assert report.is_valid is True


def test_invalid_report_detects_multiple_problems(
    valid_market_data,
):
    """Report mode should detect multiple problems simultaneously."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "close"] = -10.0
    invalid_data.loc[1, "volume"] = -100

    report = generate_validation_report(
        invalid_data
    )

    assert report.invalid_price_count == 1

    assert report.negative_volume_count == 1

    assert report.is_valid is False


def test_report_detects_duplicates(valid_market_data):
    """Validation report should count duplicate observations."""

    duplicate_row = valid_market_data.iloc[[0]]

    invalid_data = pd.concat(
        [
            valid_market_data,
            duplicate_row,
        ],
        ignore_index=True,
    )

    report = generate_validation_report(
        invalid_data
    )

    # Both conflicting rows are counted because keep=False.
    assert report.duplicate_observation_count == 2

    assert report.is_valid is False


def test_report_detects_missing_values(valid_market_data):
    """Validation report should count missing required values."""

    invalid_data = valid_market_data.copy()

    invalid_data.loc[0, "close"] = None

    report = generate_validation_report(
        invalid_data
    )

    assert report.missing_value_count == 1

    assert report.is_valid is False


def test_empty_data_report_is_invalid():
    """Empty data should produce an invalid diagnostic report."""

    empty_data = pd.DataFrame()

    report = generate_validation_report(
        empty_data
    )

    assert report.row_count == 0
    assert report.symbol_count == 0
    assert report.is_valid is False