"""Tests for QuantAlpha short-term reversal factors."""

import pandas as pd
import pytest

from quantalpha.factors import ReversalFactor


@pytest.fixture
def reversal_market_data():
    """
    Create deterministic multi-asset price data.

    AAA rises:
        100 → 110 → 121 → 133.1 → 146.41

    BBB falls:
        200 → 180 → 162 → 145.8 → 131.22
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
                162.0,
                145.8,
                131.22,
            ],
        }
    )


def test_reversal_name():
    factor = ReversalFactor(
        lookback=5
    )

    assert factor.name == "reversal_5"


def test_reversal_metadata():
    factor = ReversalFactor(
        lookback=5
    )

    assert factor.metadata.family == "reversal"

    assert (
        factor.metadata.higher_is_better
        is True
    )


def test_two_period_reversal_for_winner(
    reversal_market_data,
):
    factor = ReversalFactor(
        lookback=2
    )

    result = factor.compute(
        reversal_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    expected = -(
        (121.0 / 100.0) - 1.0
    )

    assert aaa.iloc[2]["factor_value"] == pytest.approx(
        expected
    )


def test_two_period_reversal_for_loser(
    reversal_market_data,
):
    factor = ReversalFactor(
        lookback=2
    )

    result = factor.compute(
        reversal_market_data
    )

    bbb = result[
        result["symbol"] == "BBB"
    ]

    expected = -(
        (162.0 / 200.0) - 1.0
    )

    assert bbb.iloc[2]["factor_value"] == pytest.approx(
        expected
    )

    assert bbb.iloc[2]["factor_value"] > 0


def test_recent_loser_scores_above_recent_winner(
    reversal_market_data,
):
    factor = ReversalFactor(
        lookback=2
    )

    result = factor.compute(
        reversal_market_data
    )

    date = pd.Timestamp(
        "2025-01-03"
    )

    cross_section = result[
        result["date"] == date
    ]

    aaa_score = cross_section.loc[
        cross_section["symbol"] == "AAA",
        "factor_value",
    ].iloc[0]

    bbb_score = cross_section.loc[
        cross_section["symbol"] == "BBB",
        "factor_value",
    ].iloc[0]

    assert bbb_score > aaa_score


def test_initial_values_are_missing(
    reversal_market_data,
):
    factor = ReversalFactor(
        lookback=2
    )

    result = factor.compute(
        reversal_market_data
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


def test_reversal_does_not_cross_symbols(
    reversal_market_data,
):
    factor = ReversalFactor(
        lookback=1
    )

    result = factor.compute(
        reversal_market_data
    )

    first_rows = (
        result
        .groupby("symbol")
        .head(1)
    )

    assert (
        first_rows["factor_value"]
        .isna()
        .all()
    )


def test_zero_lookback_raises_error():
    with pytest.raises(ValueError):
        ReversalFactor(
            lookback=0
        )


def test_negative_lookback_raises_error():
    with pytest.raises(ValueError):
        ReversalFactor(
            lookback=-5
        )


def test_non_integer_lookback_raises_error():
    with pytest.raises(TypeError):
        ReversalFactor(
            lookback=5.5
        )


def test_reversal_output_uses_canonical_schema(
    reversal_market_data,
):
    factor = ReversalFactor(
        lookback=2
    )

    result = factor.compute(
        reversal_market_data
    )

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]