"""Realized volatility factor implementations for QuantAlpha."""

from __future__ import annotations

import math

import pandas as pd

from quantalpha.factors.base import BaseFactor
from quantalpha.factors.metadata import FactorMetadata


class RealizedVolatilityFactor(BaseFactor):
    """
    Rolling realized volatility factor.

    The factor calculates simple returns independently for each symbol
    and then estimates the rolling sample standard deviation of those
    returns.

    Parameters
    ----------
    window : int
        Number of return observations used in the rolling volatility
        estimate.

    annualize : bool, default=False
        Whether to annualize the volatility estimate.

    periods_per_year : int, default=252
        Number of return periods per year. Used only when annualization
        is enabled.

    Examples
    --------
    Twenty-observation realized volatility:

        RealizedVolatilityFactor(window=20)

    Sixty-observation realized volatility:

        RealizedVolatilityFactor(window=60)

    Annualized twenty-day volatility:

        RealizedVolatilityFactor(
            window=20,
            annualize=True,
            periods_per_year=252,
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
        window: int,
        annualize: bool = False,
        periods_per_year: int = 252,
    ) -> None:
        """Initialize the realized volatility factor."""

        if not isinstance(window, int):
            raise TypeError(
                "window must be an integer."
            )

        if window < 2:
            raise ValueError(
                "window must be greater than or equal to 2."
            )

        if not isinstance(annualize, bool):
            raise TypeError(
                "annualize must be a boolean."
            )

        if not isinstance(periods_per_year, int):
            raise TypeError(
                "periods_per_year must be an integer."
            )

        if periods_per_year < 1:
            raise ValueError(
                "periods_per_year must be greater than or equal to 1."
            )

        self.window = window
        self.annualize = annualize
        self.periods_per_year = periods_per_year

    @property
    def metadata(self) -> FactorMetadata:
        """Return metadata describing the volatility factor."""

        if self.annualize:
            factor_name = (
                f"realized_volatility_{self.window}_annualized"
            )

            description = (
                f"Annualized rolling sample standard deviation of "
                f"returns over {self.window} observations."
            )

        else:
            factor_name = (
                f"realized_volatility_{self.window}"
            )

            description = (
                f"Rolling sample standard deviation of returns over "
                f"{self.window} observations."
            )

        return FactorMetadata(
            name=factor_name,
            family="volatility",
            description=description,
            higher_is_better=False,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute rolling realized volatility independently for
        each symbol.
        """

        returns = (
            df.groupby(
                "symbol",
                sort=False,
            )["close"]
            .pct_change(
                fill_method=None,
            )
        )

        volatility = (
            returns.groupby(
                df["symbol"],
                sort=False,
            )
            .rolling(
                window=self.window,
                min_periods=self.window,
            )
            .std(ddof=1)
            .reset_index(
                level=0,
                drop=True,
            )
            .sort_index()
        )

        if self.annualize:
            volatility = (
                volatility
                * math.sqrt(self.periods_per_year)
            )

        return volatility