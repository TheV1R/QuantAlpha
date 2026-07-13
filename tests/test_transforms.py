"""Tests for QuantAlpha cross-sectional transforms."""
import numpy as np
import pandas as pd
import pytest

from quantalpha.transforms import (
    align_factor_direction,
    rank_cross_section,
    validate_factor_panel,
    winsorize_cross_section,
    zscore_cross_section,
)


@pytest.fixture
def factor_panel():
    """Create deterministic multi-date factor data."""

    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-02",
                ]
            ),
            "symbol": [
                "AAA",
                "BBB",
                "CCC",
                "DDD",
                "AAA",
                "BBB",
                "CCC",
                "DDD",
            ],
            "factor_name": [
                "momentum_20",
                "momentum_20",
                "momentum_20",
                "momentum_20",
                "momentum_20",
                "momentum_20",
                "momentum_20",
                "momentum_20",
            ],
            "factor_value": [
                1.0,
                2.0,
                3.0,
                100.0,
                10.0,
                20.0,
                30.0,
                40.0,
            ],
        }
    )


def test_valid_factor_panel_passes(
    factor_panel,
):
    validate_factor_panel(
        factor_panel
    )


def test_empty_factor_panel_raises_error():
    with pytest.raises(ValueError):
        validate_factor_panel(
            pd.DataFrame()
        )


def test_missing_factor_column_raises_error(
    factor_panel,
):
    invalid_data = factor_panel.drop(
        columns=["factor_value"]
    )

    with pytest.raises(ValueError):
        validate_factor_panel(
            invalid_data
        )


def test_non_numeric_factor_value_raises_error(
    factor_panel,
):
    invalid_data = factor_panel.copy()

    invalid_data["factor_value"] = (
        invalid_data["factor_value"]
        .astype(str)
    )

    with pytest.raises(TypeError):
        validate_factor_panel(
            invalid_data
        )


def test_duplicate_factor_observation_raises_error(
    factor_panel,
):
    duplicate = factor_panel.iloc[[0]]

    invalid_data = pd.concat(
        [
            factor_panel,
            duplicate,
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        validate_factor_panel(
            invalid_data
        )


def test_winsorization_clips_outlier(
    factor_panel,
):
    result = winsorize_cross_section(
        factor_panel,
        lower_quantile=0.0,
        upper_quantile=0.75,
    )

    first_date = result[
        result["date"]
        == pd.Timestamp("2025-01-01")
    ]

    expected_upper_bound = pd.Series(
        [1.0, 2.0, 3.0, 100.0]
    ).quantile(0.75)

    assert (
        first_date["factor_value"].max()
        == pytest.approx(expected_upper_bound)
    )


def test_winsorization_is_date_specific(
    factor_panel,
):
    result = winsorize_cross_section(
        factor_panel,
        lower_quantile=0.0,
        upper_quantile=0.75,
    )

    second_date = result[
        result["date"]
        == pd.Timestamp("2025-01-02")
    ]

    expected_upper_bound = pd.Series(
        [10.0, 20.0, 30.0, 40.0]
    ).quantile(0.75)

    assert (
        second_date["factor_value"].max()
        == pytest.approx(expected_upper_bound)
    )


def test_invalid_winsorization_quantiles(
    factor_panel,
):
    with pytest.raises(ValueError):
        winsorize_cross_section(
            factor_panel,
            lower_quantile=0.90,
            upper_quantile=0.10,
        )


def test_zscore_has_zero_cross_sectional_mean(
    factor_panel,
):
    result = zscore_cross_section(
        factor_panel
    )

    means = result.groupby(
        [
            "date",
            "factor_name",
        ]
    )["factor_value"].mean()

    assert (
        means.abs() < 1e-12
    ).all()


def test_zscore_has_unit_population_std(
    factor_panel,
):
    result = zscore_cross_section(
        factor_panel,
        ddof=0,
    )

    standard_deviations = result.groupby(
        [
            "date",
            "factor_name",
        ]
    )["factor_value"].std(
        ddof=0
    )

    assert np.allclose(
        standard_deviations.to_numpy(),
        1.0,
    )


def test_constant_cross_section_maps_to_zero():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2025-01-01"] * 3
            ),
            "symbol": [
                "AAA",
                "BBB",
                "CCC",
            ],
            "factor_name": [
                "test_factor",
                "test_factor",
                "test_factor",
            ],
            "factor_value": [
                5.0,
                5.0,
                5.0,
            ],
        }
    )

    result = zscore_cross_section(
        data
    )

    assert (
        result["factor_value"] == 0.0
    ).all()


def test_rank_cross_section(
    factor_panel,
):
    result = rank_cross_section(
        factor_panel
    )

    first_date = result[
        result["date"]
        == pd.Timestamp("2025-01-01")
    ]

    aaa_rank = first_date.loc[
        first_date["symbol"] == "AAA",
        "factor_value",
    ].iloc[0]

    ddd_rank = first_date.loc[
        first_date["symbol"] == "DDD",
        "factor_value",
    ].iloc[0]

    assert aaa_rank == pytest.approx(
        0.25
    )

    assert ddd_rank == pytest.approx(
        1.0
    )


def test_rank_handles_ties():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2025-01-01"] * 3
            ),
            "symbol": [
                "AAA",
                "BBB",
                "CCC",
            ],
            "factor_name": [
                "test_factor",
                "test_factor",
                "test_factor",
            ],
            "factor_value": [
                1.0,
                1.0,
                3.0,
            ],
        }
    )

    result = rank_cross_section(
        data,
        method="average",
    )

    tied_values = result.loc[
        result["symbol"].isin(
            ["AAA", "BBB"]
        ),
        "factor_value",
    ]

    assert tied_values.nunique() == 1


def test_invalid_rank_method(
    factor_panel,
):
    with pytest.raises(ValueError):
        rank_cross_section(
            factor_panel,
            method="unknown",
        )


def test_direction_alignment_preserves_positive_direction(
    factor_panel,
):
    result = align_factor_direction(
        factor_panel,
        higher_is_better=True,
    )

    pd.testing.assert_series_equal(
        result["factor_value"],
        factor_panel["factor_value"],
    )


def test_direction_alignment_reverses_negative_direction(
    factor_panel,
):
    result = align_factor_direction(
        factor_panel,
        higher_is_better=False,
    )

    expected = (
        -factor_panel["factor_value"]
    )

    pd.testing.assert_series_equal(
        result["factor_value"],
        expected,
    )


def test_invalid_direction_type(
    factor_panel,
):
    with pytest.raises(TypeError):
        align_factor_direction(
            factor_panel,
            higher_is_better="yes",
        )


def test_transforms_preserve_original_data(
    factor_panel,
):
    original = factor_panel.copy(
        deep=True
    )

    winsorize_cross_section(
        factor_panel
    )

    zscore_cross_section(
        factor_panel
    )

    rank_cross_section(
        factor_panel
    )

    pd.testing.assert_frame_equal(
        factor_panel,
        original,
    )