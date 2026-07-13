import numpy as np
import pandas as pd
import pytest

from quantalpha.data.returns import (
    calculate_cumulative_returns,
    calculate_forward_returns,
    calculate_log_returns,
    calculate_simple_returns,
    calculate_trailing_returns,
)


@pytest.fixture
def market_data():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                ]
            ),
            "symbol": [
                "AAA",
                "AAA",
                "AAA",
                "BBB",
                "BBB",
                "BBB",
            ],
            "close": [
                100.0,
                110.0,
                121.0,
                200.0,
                180.0,
                198.0,
            ],
        }
    )


def test_simple_returns(market_data):
    result = calculate_simple_returns(market_data)

    aaa = result[result["symbol"] == "AAA"]

    assert np.isnan(aaa.iloc[0]["return_1d"])
    assert aaa.iloc[1]["return_1d"] == pytest.approx(0.10)
    assert aaa.iloc[2]["return_1d"] == pytest.approx(0.10)


def test_returns_do_not_cross_symbol_boundaries(market_data):
    result = calculate_simple_returns(market_data)

    first_rows = result.groupby("symbol").head(1)

    assert first_rows["return_1d"].isna().all()


def test_log_returns(market_data):
    result = calculate_log_returns(market_data)

    aaa = result[result["symbol"] == "AAA"]

    expected = np.log(110.0 / 100.0)

    assert aaa.iloc[1]["log_return_1d"] == pytest.approx(
        expected
    )


def test_trailing_returns(market_data):
    result = calculate_trailing_returns(
        market_data,
        window=2,
    )

    aaa = result[result["symbol"] == "AAA"]

    assert aaa.iloc[2]["trailing_return_2d"] == pytest.approx(
        0.21
    )


def test_forward_returns(market_data):
    result = calculate_forward_returns(
        market_data,
        horizon=2,
    )

    aaa = result[result["symbol"] == "AAA"]

    assert aaa.iloc[0]["forward_return_2d"] == pytest.approx(
        0.21
    )

    assert np.isnan(
        aaa.iloc[1]["forward_return_2d"]
    )


def test_forward_returns_do_not_cross_symbols(market_data):
    result = calculate_forward_returns(
        market_data,
        horizon=1,
    )

    last_rows = result.groupby("symbol").tail(1)

    assert last_rows["forward_return_1d"].isna().all()


def test_cumulative_returns(market_data):
    returns_df = calculate_simple_returns(market_data)

    result = calculate_cumulative_returns(returns_df)

    aaa = result[result["symbol"] == "AAA"]

    assert aaa.iloc[-1]["cumulative_return"] == pytest.approx(
        0.21
    )


def test_invalid_period_raises_error(market_data):
    with pytest.raises(ValueError):
        calculate_simple_returns(
            market_data,
            periods=0,
        )
