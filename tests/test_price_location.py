"""Tests for QuantAlpha price-location factors."""

import pandas as pd
import pytest

from quantalpha.factors import HighProximityFactor


@pytest.fixture
def price_location_market_data():
    """
    Create deterministic multi-asset price data.

    AAA:
        100 → 110 → 120 → 108 → 114 → 126

    BBB:
        200 → 180 → 160 → 170 → 150 → 140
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
                120.0,
                108.0,
                114.0,
                126.0,
                200.0,
                180.0,
                160.0,
                170.0,
                150.0,
                140.0,
            ],
        }
    )


def test_high_proximity_name():
    factor = HighProximityFactor(
        window=252
    )

    assert factor.name == "high_proximity_252"


def test_high_proximity_metadata():
    factor = HighProximityFactor(
        window=252
    )

    assert (
        factor.metadata.family
        == "price_location"
    )

    assert (
        factor.metadata.higher_is_better
        is True
    )


def test_price_at_rolling_high_scores_one(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    # On the third observation:
    # closes = [100, 110, 120]
    # rolling high = 120
    # proximity = 120 / 120 = 1

    assert aaa.iloc[2]["factor_value"] == pytest.approx(
        1.0
    )


def test_price_below_rolling_high(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    # On fourth observation:
    # rolling closes = [110, 120, 108]
    # rolling high = 120

    expected = 108.0 / 120.0

    assert aaa.iloc[3]["factor_value"] == pytest.approx(
        expected
    )


def test_rolling_high_moves_with_window(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    # Fifth observation window:
    # [120, 108, 114]
    # rolling high = 120

    expected = 114.0 / 120.0

    assert aaa.iloc[4]["factor_value"] == pytest.approx(
        expected
    )


def test_new_high_scores_one(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    # Final window:
    # [108, 114, 126]
    # current price creates new rolling high

    assert aaa.iloc[5]["factor_value"] == pytest.approx(
        1.0
    )


def test_declining_asset_has_lower_proximity(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    bbb = result[
        result["symbol"] == "BBB"
    ]

    # Third observation:
    # [200, 180, 160]
    # proximity = 160 / 200

    expected = 160.0 / 200.0

    assert bbb.iloc[2]["factor_value"] == pytest.approx(
        expected
    )


def test_initial_values_are_missing(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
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


def test_high_proximity_does_not_cross_symbols(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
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


def test_factor_values_do_not_exceed_one(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    valid_values = (
        result["factor_value"]
        .dropna()
    )

    assert (
        valid_values <= 1.0
    ).all()


def test_window_below_two_raises_error():
    with pytest.raises(ValueError):
        HighProximityFactor(
            window=1
        )


def test_non_integer_window_raises_error():
    with pytest.raises(TypeError):
        HighProximityFactor(
            window=252.0
        )


def test_output_uses_canonical_schema(
    price_location_market_data,
):
    factor = HighProximityFactor(
        window=3
    )

    result = factor.compute(
        price_location_market_data
    )

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]