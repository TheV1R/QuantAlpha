"""Tests for QuantAlpha realized volatility factors."""

import math

import pandas as pd
import pytest

from quantalpha.factors import RealizedVolatilityFactor


@pytest.fixture
def volatility_market_data():
    """
    Create deterministic multi-asset price data.

    The prices are constructed so that return volatility can be
    calculated and verified exactly.
    """

    dates = pd.date_range(
        start="2025-01-01",
        periods=6,
        freq="D",
    )

    return pd.DataFrame(
        {
            "date": list(dates) + list(dates),
            "symbol": (
                ["AAA"] * 6
                + ["BBB"] * 6
            ),
            "close": [
                100.0,
                110.0,
                104.5,
                114.95,
                109.2025,
                120.12275,
                200.0,
                180.0,
                189.0,
                170.1,
                178.605,
                160.7445,
            ],
        }
    )


def test_volatility_name():
    factor = RealizedVolatilityFactor(
        window=3
    )

    assert (
        factor.name
        == "realized_volatility_3"
    )


def test_annualized_volatility_name():
    factor = RealizedVolatilityFactor(
        window=20,
        annualize=True,
    )

    assert (
        factor.name
        == "realized_volatility_20_annualized"
    )


def test_volatility_metadata():
    factor = RealizedVolatilityFactor(
        window=3
    )

    assert (
        factor.metadata.family
        == "volatility"
    )

    assert (
        factor.metadata.higher_is_better
        is False
    )


def test_three_period_volatility(
    volatility_market_data,
):
    factor = RealizedVolatilityFactor(
        window=3
    )

    result = factor.compute(
        volatility_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    expected_returns = pd.Series(
        [
            0.10,
            -0.05,
            0.10,
        ]
    )

    expected_volatility = (
        expected_returns.std(ddof=1)
    )

    assert aaa.iloc[3]["factor_value"] == pytest.approx(
        expected_volatility
    )


def test_initial_values_are_missing(
    volatility_market_data,
):
    factor = RealizedVolatilityFactor(
        window=3
    )

    result = factor.compute(
        volatility_market_data
    )

    initial_rows = (
        result
        .groupby("symbol")
        .head(3)
    )

    assert (
        initial_rows["factor_value"]
        .isna()
        .all()
    )


def test_volatility_does_not_cross_symbols(
    volatility_market_data,
):
    factor = RealizedVolatilityFactor(
        window=2
    )

    result = factor.compute(
        volatility_market_data
    )

    initial_rows = (
        result
        .groupby("symbol")
        .head(2)
    )

    assert (
        initial_rows["factor_value"]
        .isna()
        .all()
    )


def test_annualization(
    volatility_market_data,
):
    raw_factor = RealizedVolatilityFactor(
        window=3,
        annualize=False,
    )

    annualized_factor = RealizedVolatilityFactor(
        window=3,
        annualize=True,
        periods_per_year=252,
    )

    raw_result = raw_factor.compute(
        volatility_market_data
    )

    annualized_result = annualized_factor.compute(
        volatility_market_data
    )

    raw_value = raw_result.iloc[3][
        "factor_value"
    ]

    annualized_value = annualized_result.iloc[3][
        "factor_value"
    ]

    assert annualized_value == pytest.approx(
        raw_value * math.sqrt(252)
    )


def test_constant_returns_have_zero_volatility():
    dates = pd.date_range(
        start="2025-01-01",
        periods=5,
        freq="D",
    )

    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["AAA"] * 5,
            "close": [
                100.0,
                110.0,
                121.0,
                133.1,
                146.41,
            ],
        }
    )

    factor = RealizedVolatilityFactor(
        window=3
    )

    result = factor.compute(data)

    assert result.iloc[3][
        "factor_value"
    ] == pytest.approx(
        0.0,
        abs=1e-12,
    )


def test_window_below_two_raises_error():
    with pytest.raises(ValueError):
        RealizedVolatilityFactor(
            window=1
        )


def test_non_integer_window_raises_error():
    with pytest.raises(TypeError):
        RealizedVolatilityFactor(
            window=20.5
        )


def test_invalid_annualize_type_raises_error():
    with pytest.raises(TypeError):
        RealizedVolatilityFactor(
            window=20,
            annualize="yes",
        )


def test_invalid_periods_per_year_raises_error():
    with pytest.raises(ValueError):
        RealizedVolatilityFactor(
            window=20,
            periods_per_year=0,
        )


def test_non_integer_periods_per_year_raises_error():
    with pytest.raises(TypeError):
        RealizedVolatilityFactor(
            window=20,
            periods_per_year=252.0,
        )


def test_volatility_output_uses_canonical_schema(
    volatility_market_data,
):
    factor = RealizedVolatilityFactor(
        window=3
    )

    result = factor.compute(
        volatility_market_data
    )

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]