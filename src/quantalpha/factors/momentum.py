"""Momentum factor implementations for QuantAlpha."""

from __future__ import annotations

import pandas as pd

from quantalpha.factors.base import BaseFactor
from quantalpha.factors.metadata import FactorMetadata


class MomentumFactor(BaseFactor):
    """
    Price momentum factor with optional recent-period exclusion.

    The factor measures price performance between an older reference
    observation and either the current observation or an observation
    shifted backward by ``skip_period``.

    Parameters
    ----------
    lookback : int
        Number of observations between the current observation and
        the beginning of the momentum measurement window.

    skip_period : int, default=0
        Number of most recent observations excluded from the momentum
        measurement.

    Examples
    --------
    Standard 20-observation momentum:

        MomentumFactor(lookback=20)

    Standard 60-observation momentum:

        MomentumFactor(lookback=60)

    252-observation momentum excluding the latest 21 observations:

        MomentumFactor(
            lookback=252,
            skip_period=21,
        )
    """

    required_columns = {
        "date",
        "symbol",
        "close",
    }

    def __init__(
        self,
        *,
        lookback: int,
        skip_period: int = 0,
    ) -> None:
        """
        Initialize the momentum factor.
        """

        if not isinstance(lookback, int):
            raise TypeError(
                "lookback must be an integer."
            )

        if not isinstance(skip_period, int):
            raise TypeError(
                "skip_period must be an integer."
            )

        if lookback < 1:
            raise ValueError(
                "lookback must be greater than or equal to 1."
            )

        if skip_period < 0:
            raise ValueError(
                "skip_period must be greater than or equal to 0."
            )

        if skip_period >= lookback:
            raise ValueError(
                "skip_period must be smaller than lookback."
            )

        self.lookback = lookback
        self.skip_period = skip_period

    @property
    def metadata(self) -> FactorMetadata:
        """
        Return metadata describing the momentum factor.
        """

        if self.skip_period == 0:
            factor_name = (
                f"momentum_{self.lookback}"
            )

            description = (
                f"{self.lookback}-observation price momentum."
            )

        else:
            factor_name = (
                f"momentum_{self.lookback}"
                f"_skip_{self.skip_period}"
            )

            description = (
                f"{self.lookback}-observation price momentum "
                f"excluding the most recent "
                f"{self.skip_period} observations."
            )

        return FactorMetadata(
            name=factor_name,
            family="momentum",
            description=description,
            higher_is_better=True,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute raw momentum values independently for each symbol.
        """

        grouped_close = df.groupby(
            "symbol",
            sort=False,
        )["close"]

        start_price = grouped_close.shift(
            self.lookback
        )

        if self.skip_period == 0:
            end_price = df["close"]

        else:
            end_price = grouped_close.shift(
                self.skip_period
            )

        momentum = (
            end_price / start_price
        ) - 1.0

        return momentum

    