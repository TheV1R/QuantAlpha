import pandas as pd
import pytest

from quantalpha.data.loaders import (
    load_csv,
    load_parquet,
    standardize_market_data,
)

from quantalpha.utils.exceptions import DataLoadingError


@pytest.fixture
def raw_market_data():
    return pd.DataFrame(
        {
            "Date": [
                "2025-01-02",
                "2025-01-01",
            ],
            "Ticker": [
                " aaa ",
                "aaa",
            ],
            "Open": [
                103.0,
                100.0,
            ],
            "High": [
                108.0,
                105.0,
            ],
            "Low": [
                102.0,
                99.0,
            ],
            "Close": [
                107.0,
                103.0,
            ],
            "Volume": [
                120000,
                100000,
            ],
        }
    )


def test_standardization_normalizes_columns(raw_market_data):
    result = standardize_market_data(raw_market_data)

    expected_columns = {
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    assert expected_columns.issubset(result.columns)


def test_standardization_normalizes_symbols(raw_market_data):
    result = standardize_market_data(raw_market_data)

    assert set(result["symbol"]) == {"AAA"}


def test_standardization_parses_dates(raw_market_data):
    result = standardize_market_data(raw_market_data)

    assert pd.api.types.is_datetime64_any_dtype(
        result["date"]
    )


def test_standardization_sorts_data(raw_market_data):
    result = standardize_market_data(raw_market_data)

    assert result["date"].is_monotonic_increasing


def test_csv_loader(raw_market_data, tmp_path):
    csv_path = tmp_path / "market_data.csv"

    raw_market_data.to_csv(
        csv_path,
        index=False,
    )

    result = load_csv(csv_path)

    assert len(result) == 2
    assert result.iloc[0]["symbol"] == "AAA"


def test_parquet_loader(raw_market_data, tmp_path):
    parquet_path = tmp_path / "market_data.parquet"

    raw_market_data.to_parquet(
        parquet_path,
        index=False,
    )

    result = load_parquet(parquet_path)

    assert len(result) == 2
    assert result.iloc[0]["symbol"] == "AAA"


def test_missing_csv_raises_loading_error(tmp_path):
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(DataLoadingError):
        load_csv(missing_path)