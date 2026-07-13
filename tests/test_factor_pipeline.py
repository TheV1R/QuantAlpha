"""Tests for the QuantAlpha integrated factor pipeline."""

import numpy as np
import pandas as pd
import pytest

from quantalpha.factors import (
    MomentumFactor,
    RealizedVolatilityFactor,
    ReversalFactor,
)
from quantalpha.pipeline import (
    FactorPipeline,
    FactorPipelineConfig,
)


@pytest.fixture
def pipeline_market_data():
    """Create deterministic multi-asset market data."""

    dates = pd.date_range(
        start="2025-01-01",
        periods=8,
        freq="D",
    )

    symbols = [
        "AAA",
        "BBB",
        "CCC",
        "DDD",
    ]

    price_paths = {
        "AAA": [
            100.0,
            105.0,
            110.0,
            116.0,
            122.0,
            128.0,
            135.0,
            142.0,
        ],
        "BBB": [
            100.0,
            98.0,
            96.0,
            94.0,
            92.0,
            90.0,
            88.0,
            86.0,
        ],
        "CCC": [
            100.0,
            110.0,
            99.0,
            108.0,
            97.0,
            106.0,
            95.0,
            104.0,
        ],
        "DDD": [
            100.0,
            101.0,
            102.0,
            103.0,
            104.0,
            105.0,
            106.0,
            107.0,
        ],
    }

    frames = []

    for symbol in symbols:
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": symbol,
                    "close": price_paths[
                        symbol
                    ],
                }
            )
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


@pytest.fixture
def pipeline_factors():
    """Create factors used in pipeline integration tests."""

    return [
        MomentumFactor(
            lookback=2
        ),
        ReversalFactor(
            lookback=1
        ),
        RealizedVolatilityFactor(
            window=2
        ),
    ]


def test_pipeline_requires_factors():
    with pytest.raises(ValueError):
        FactorPipeline(
            factors=[]
        )


def test_pipeline_rejects_non_factor_objects():
    with pytest.raises(TypeError):
        FactorPipeline(
            factors=[
                "not_a_factor"
            ]
        )


def test_pipeline_rejects_duplicate_names():
    with pytest.raises(ValueError):
        FactorPipeline(
            factors=[
                MomentumFactor(
                    lookback=20
                ),
                MomentumFactor(
                    lookback=20
                ),
            ]
        )


def test_pipeline_rejects_invalid_config(
    pipeline_factors,
):
    with pytest.raises(TypeError):
        FactorPipeline(
            factors=pipeline_factors,
            config="invalid",
        )


def test_pipeline_factor_names(
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
    )

    assert pipeline.factor_names == [
        "momentum_2",
        "reversal_1",
        "realized_volatility_2",
    ]


def test_compute_factors_combines_all_factors(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
        config=FactorPipelineConfig(
            align_directions=False,
            winsorize=False,
            zscore=False,
            rank=False,
        ),
    )

    result = pipeline.compute_factors(
        pipeline_market_data
    )

    assert set(
        result["factor_name"].unique()
    ) == {
        "momentum_2",
        "reversal_1",
        "realized_volatility_2",
    }


def test_compute_factor_row_count(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
    )

    result = pipeline.compute_factors(
        pipeline_market_data
    )

    expected_rows = (
        len(pipeline_market_data)
        * len(pipeline_factors)
    )

    assert len(result) == expected_rows


def test_direction_alignment_reverses_volatility(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
        config=FactorPipelineConfig(
            align_directions=True,
            winsorize=False,
            zscore=False,
            rank=False,
        ),
    )

    raw = pipeline.compute_factors(
        pipeline_market_data
    )

    aligned = pipeline.align_directions(
        raw
    )

    raw_volatility = raw[
        raw["factor_name"]
        == "realized_volatility_2"
    ]["factor_value"].reset_index(
        drop=True
    )

    aligned_volatility = aligned[
        aligned["factor_name"]
        == "realized_volatility_2"
    ]["factor_value"].reset_index(
        drop=True
    )

    assert np.allclose(
        aligned_volatility.dropna().to_numpy(),
        -raw_volatility.dropna().to_numpy(),
    )


def test_direction_alignment_preserves_momentum(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
        config=FactorPipelineConfig(
            align_directions=True,
            winsorize=False,
            zscore=False,
            rank=False,
        ),
    )

    raw = pipeline.compute_factors(
        pipeline_market_data
    )

    aligned = pipeline.align_directions(
        raw
    )

    raw_momentum = raw[
        raw["factor_name"]
        == "momentum_2"
    ]["factor_value"].reset_index(
        drop=True
    )

    aligned_momentum = aligned[
        aligned["factor_name"]
        == "momentum_2"
    ]["factor_value"].reset_index(
        drop=True
    )

    pd.testing.assert_series_equal(
        raw_momentum,
        aligned_momentum,
    )


def test_pipeline_run_returns_canonical_schema(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
    )

    result = pipeline.run(
        pipeline_market_data
    )

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]


def test_pipeline_zscores_cross_sections(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
        config=FactorPipelineConfig(
            align_directions=True,
            winsorize=False,
            zscore=True,
            rank=False,
        ),
    )

    result = pipeline.run(
        pipeline_market_data
    )

    valid_groups = (
        result
        .dropna(
            subset=["factor_value"]
        )
        .groupby(
            [
                "date",
                "factor_name",
            ]
        )
        .filter(
            lambda group:
            group["factor_value"].nunique() > 1
        )
    )

    means = valid_groups.groupby(
        [
            "date",
            "factor_name",
        ]
    )["factor_value"].mean()

    assert np.allclose(
        means.to_numpy(),
        0.0,
        atol=1e-12,
    )


def test_pipeline_rank_values_are_bounded(
    pipeline_market_data,
    pipeline_factors,
):
    pipeline = FactorPipeline(
        factors=pipeline_factors,
        config=FactorPipelineConfig(
            align_directions=True,
            winsorize=False,
            zscore=False,
            rank=True,
        ),
    )

    result = pipeline.run(
        pipeline_market_data
    )

    valid_values = result[
        "factor_value"
    ].dropna()

    assert (
        valid_values > 0.0
    ).all()

    assert (
        valid_values <= 1.0
    ).all()


def test_default_config():
    config = FactorPipelineConfig()

    assert config.align_directions is True
    assert config.winsorize is True
    assert config.zscore is True
    assert config.rank is False


def test_invalid_config_quantiles():
    with pytest.raises(ValueError):
        FactorPipelineConfig(
            lower_quantile=0.90,
            upper_quantile=0.10,
        )


def test_invalid_config_boolean():
    with pytest.raises(TypeError):
        FactorPipelineConfig(
            zscore="yes"
        )


def test_pipeline_does_not_modify_market_data(
    pipeline_market_data,
    pipeline_factors,
):
    original = pipeline_market_data.copy(
        deep=True
    )

    pipeline = FactorPipeline(
        factors=pipeline_factors,
    )

    pipeline.run(
        pipeline_market_data
    )

    pd.testing.assert_frame_equal(
        pipeline_market_data,
        original,
    )