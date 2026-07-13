"""Tests for the QuantAlpha base factor framework."""

import pandas as pd
import pytest

from quantalpha.factors import (
    BaseFactor,
    FactorMetadata,
    FactorRegistry,
)


class DummyFactor(BaseFactor):
    """
    Simple test factor that returns close prices as factor values.
    """

    required_columns = {
        "date",
        "symbol",
        "close",
    }

    @property
    def metadata(self) -> FactorMetadata:
        return FactorMetadata(
            name="dummy_factor",
            family="test",
            description="Factor used for framework testing.",
            higher_is_better=True,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        return df["close"]


@pytest.fixture
def market_data():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-02",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-01",
                ]
            ),
            "symbol": [
                "AAA",
                "AAA",
                "BBB",
                "BBB",
            ],
            "close": [
                110.0,
                100.0,
                220.0,
                200.0,
            ],
        }
    )


def test_factor_name():
    factor = DummyFactor()

    assert factor.name == "dummy_factor"


def test_factor_metadata():
    factor = DummyFactor()

    assert factor.metadata.family == "test"
    assert factor.metadata.higher_is_better is True


def test_factor_compute_returns_canonical_columns(
    market_data,
):
    factor = DummyFactor()

    result = factor.compute(market_data)

    assert list(result.columns) == [
        "date",
        "symbol",
        "factor_name",
        "factor_value",
    ]


def test_factor_compute_returns_correct_values(
    market_data,
):
    factor = DummyFactor()

    result = factor.compute(market_data)

    aaa = result[
        result["symbol"] == "AAA"
    ]

    assert aaa.iloc[0]["factor_value"] == 100.0
    assert aaa.iloc[1]["factor_value"] == 110.0


def test_factor_name_column_is_correct(
    market_data,
):
    factor = DummyFactor()

    result = factor.compute(market_data)

    assert (
        result["factor_name"] == "dummy_factor"
    ).all()


def test_missing_required_column_raises_error(
    market_data,
):
    factor = DummyFactor()

    invalid_data = market_data.drop(
        columns=["close"]
    )

    with pytest.raises(ValueError):
        factor.compute(invalid_data)


def test_registry_registers_factor():
    registry = FactorRegistry()

    factor = DummyFactor()

    registry.register(factor)

    assert len(registry) == 1

    assert registry.list_factors() == [
        "dummy_factor"
    ]


def test_registry_retrieves_factor():
    registry = FactorRegistry()

    factor = DummyFactor()

    registry.register(factor)

    retrieved = registry.get(
        "dummy_factor"
    )

    assert retrieved is factor


def test_duplicate_registration_raises_error():
    registry = FactorRegistry()

    factor = DummyFactor()

    registry.register(factor)

    with pytest.raises(ValueError):
        registry.register(factor)


def test_unknown_factor_raises_error():
    registry = FactorRegistry()

    with pytest.raises(KeyError):
        registry.get("unknown_factor")
        