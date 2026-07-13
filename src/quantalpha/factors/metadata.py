"""Metadata models for QuantAlpha factors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FactorMetadata:
    """
    Descriptive metadata associated with a quantitative factor.

    Parameters
    ----------
    name : str
        Unique machine-readable factor name.

    family : str
        Factor family such as momentum, reversal, volatility,
        liquidity, or price_location.

    description : str
        Human-readable explanation of the factor.

    higher_is_better : bool
        Whether larger raw factor values represent stronger
        expected returns according to the factor hypothesis.
    """

    name: str
    family: str
    description: str
    higher_is_better: bool
