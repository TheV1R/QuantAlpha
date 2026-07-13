"""Tests for QuantAlpha liquidity and volume factors."""

import pandas as pd
import pytest

from quantalpha.factors import (
    AmihudIlliquidityFactor,
    RelativeVolumeFactor,
    VolumeAccelerationFactor,
)


@pytest.fixture
def liquidity_market_data():
    """Create deterministic multi-asset price and volume data."""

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
                121.0,
                133.1,
                146.41,
                161.051,
                200.0,
                180.0,
                162.0,
                145.8,
                131.22,
                118.098,
            ],
            "volume": [
                100.0,
                100.0,
                200.0,
                300.0,
                400.0,
                500.0,
                1000.0,
                1000.0,
                800.0,
                600.0,
                400.0,
                200.0,
            ],
        }
    )


def test_relative_volume_name():
    factor = RelativeVolumeFactor(
        window=20
    )

    assert factor.name == "relative_volume_20"


def test_relative_volume_metadata():
    factor = RelativeVolumeFactor(
        window=20
    )

    assert factor.metadata.family == "liquidity"
    assert factor.metadata.higher_is_better is True


def test_relative_volume_calculation(
    liquidity_market_data,
):
    factor = RelativeVolumeFactor(
        window=2
    )

    result = factor.compute(
        liquidity_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    expected = 200.0 / 100.0

    assert aaa.iloc[2]["factor_value"] == pytest.approx(
        expected
    )


def test_relative_volume_uses_previous_observations_only(
    liquidity_market_data,
):
    factor = RelativeVolumeFactor(
        window=2
    )

    result = factor.compute(
        liquidity_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    expected = (
        300.0
        / ((100.0 + 200.0) / 2.0)
    )

    assert aaa.iloc[3]["factor_value"] == pytest.approx(
        expected
    )


def test_relative_volume_does_not_cross_symbols(
    liquidity_market_data,
):
    factor = RelativeVolumeFactor(
        window=2
    )

    result = factor.compute(
        liquidity_market_data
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


def test_volume_acceleration_name():
    factor = VolumeAccelerationFactor(
        recent_window=2,
        baseline_window=4,
    )

    assert (
        factor.name
        == "volume_acceleration_2_4"
    )


def test_volume_acceleration_calculation(
    liquidity_market_data,
):
    factor = VolumeAccelerationFactor(
        recent_window=2,
        baseline_window=4,
    )

    result = factor.compute(
        liquidity_market_data
    )

    aaa = result[
        result["symbol"] == "AAA"
    ]

    recent_average = (
        200.0 + 300.0
    ) / 2.0

    baseline_average = (
        100.0
        + 100.0
        + 200.0
        + 300.0
    ) / 4.0

    expected = (
        recent_average / baseline_average
    ) - 1.0

    assert aaa.iloc[3]["factor_value"] == pytest.approx(
        expected
    )


def test_volume_acceleration_metadata():
    factor = VolumeAccelerationFactor(
        recent_window=5,
        baseline_window=20,
    )

    assert factor.metadata.family == "liquidity"
    assert factor.metadata.higher_is_better is True


def test_amihud_name():
    factor = AmihudIlliquidityFactor(
        window=20
    )

    assert factor.name == "amihud_illiquidity_20"


def test_amihud_metadata():
    factor = AmihudIlliquidityFactor(
        window=20
    )

    assert factor.metadata.family == "liquidity"
    assert factor.metadata.higher_is_better is False


def test_amihud_calculation():
    dates = pd.date_range(
        start="2025-01-01",
        periods=4,
        freq="D",
    )

    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["AAA"] * 4,
            "close": [
                100.0,
                110.0,
                121.0,
                133.1,
            ],
            "volume": [
                1000.0,
                1000.0,
                1000.0,
                1000.0,
            ],
        }
    )

    factor = AmihudIlliquidityFactor(
        window=2
    )

    result = factor.compute(data)

    first_illiq = (
        0.10 / (110.0 * 1000.0)
    )

    second_illiq = (
        0.10 / (121.0 * 1000.0)
    )

    expected = (
        first_illiq + second_illiq
    ) / 2.0

    assert result.iloc[2]["factor_value"] == pytest.approx(
        expected
    )


def test_amihud_does_not_cross_symbols(
    liquidity_market_data,
):
    factor = AmihudIlliquidityFactor(
        window=2
    )

    result = factor.compute(
        liquidity_market_data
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


def test_invalid_relative_volume_window():
    with pytest.raises(ValueError):
        RelativeVolumeFactor(
            window=0
        )


def test_non_integer_relative_volume_window():
    with pytest.raises(TypeError):
        RelativeVolumeFactor(
            window=20.5
        )


def test_recent_window_must_be_smaller():
    with pytest.raises(ValueError):
        VolumeAccelerationFactor(
            recent_window=20,
            baseline_window=20,
        )


def test_invalid_recent_window():
    with pytest.raises(ValueError):
        VolumeAccelerationFactor(
            recent_window=0,
            baseline_window=20,
        )


def test_non_integer_baseline_window():
    with pytest.raises(TypeError):
        VolumeAccelerationFactor(
            recent_window=5,
            baseline_window=20.5,
        )


def test_invalid_amihud_window():
    with pytest.raises(ValueError):
        AmihudIlliquidityFactor(
            window=0
        )


def test_liquidity_factor_output_schema(
    liquidity_market_data,
):
    factor = RelativeVolumeFactor(
        window=2
    )

    result = factor.compute(
        liquidity_market_data
    )

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]
