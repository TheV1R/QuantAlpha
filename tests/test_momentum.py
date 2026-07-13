"""Tests for QuantAlpha momentum factors."""

import pandas as pd
import pytest

from quantalpha.factors import MomentumFactor


@pytest.fixture
def momentum_market_data():
    """
    Create deterministic multi-asset price data.

    AAA:
        100 → 110 → 121 → 133.1 → 146.41

    BBB:
        200 → 180 → 198 → 217.8 → 239.58
    """

    dates = pd.date_range(
        start="2025-01-01",
        periods=5,
        freq="D",
    )

    return pd.DataFrame(
        {
            "date": list(dates) + list(dates),
            "symbol": (
                ["AAA"] * 5
                + ["BBB"] * 5
            ),
            "close": [
                100.0,
                110.0,
                121.0,
                133.1,
                146.41,
                200.0,
                180.0,
                198.0,
                217.8,
                239.58,
            ],
        }
    )


def test_momentum_name_without_skip():
    factor = MomentumFactor(
        lookback=20
    )

    assert factor.name == "momentum_20"


def test_momentum_name_with_skip():
    factor = MomentumFactor(
        lookback=252,
        skip_period=21,
    )

    assert (
        factor.name
        == "momentum_252_skip_21"
    )


def test_momentum_metadata():
    factor = MomentumFactor(
        lookback=20
    )

    assert factor.metadata.family == "momentum"

    assert (
        factor.metadata.higher_is_better
        is True
    )


def test_two_period_momentum(
    momentum_market_data,
):
    factor = MomentumFactor(
        lookback=2
    )

    result = factor.compute(
        momentum_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    assert aaa.iloc[0]["factor_value"] != (
        aaa.iloc[0]["factor_value"]
    )

    assert aaa.iloc[1]["factor_value"] != (
        aaa.iloc[1]["factor_value"]
    )

    assert aaa.iloc[2]["factor_value"] == pytest.approx(
        0.21
    )


def test_skip_period_momentum(
    momentum_market_data,
):
    factor = MomentumFactor(
        lookback=4,
        skip_period=1,
    )

    result = factor.compute(
        momentum_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    expected = (
        133.1 / 100.0
    ) - 1.0

    assert aaa.iloc[4]["factor_value"] == pytest.approx(
        expected
    )


def test_momentum_does_not_cross_symbols(
    momentum_market_data,
):
    factor = MomentumFactor(
        lookback=2
    )

    result = factor.compute(
        momentum_market_data
    )

    first_two_per_symbol = (
        result
        .groupby("symbol")
        .head(2)
    )

    assert (
        first_two_per_symbol["factor_value"]
        .isna()
        .all()
    )


def test_invalid_zero_lookback():
    with pytest.raises(ValueError):
        MomentumFactor(
            lookback=0
        )


def test_negative_skip_period():
    with pytest.raises(ValueError):
        MomentumFactor(
            lookback=20,
            skip_period=-1,
        )


def test_skip_period_cannot_equal_lookback():
    with pytest.raises(ValueError):
        MomentumFactor(
            lookback=20,
            skip_period=20,
        )


def test_non_integer_lookback():
    with pytest.raises(TypeError):
        MomentumFactor(
            lookback=20.5
        )


def test_factor_output_uses_canonical_schema(
    momentum_market_data,
):
    factor = MomentumFactor(
        lookback=2
    )

    result = factor.compute(
        momentum_market_data
    )

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]