"""Short-term reversal factor implementations for QuantAlpha."""

from __future__ import annotations

import pandas as pd

from quantalpha.factors.base import BaseFactor
from quantalpha.factors.metadata import FactorMetadata


class ReversalFactor(BaseFactor):
    """
    Short-term price reversal factor.

    The factor is defined as the negative trailing return over a
    specified lookback window.

    A recent loser therefore receives a positive reversal score,
    while a recent winner receives a negative reversal score.

    Parameters
    ----------
    lookback : int
        Number of historical observations used to calculate the
        trailing return.

    Examples
    --------
    Five-observation reversal:

        ReversalFactor(lookback=5)

    Ten-observation reversal:

        ReversalFactor(lookback=10)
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
    ) -> None:
        """Initialize the reversal factor."""

        if not isinstance(lookback, int):
            raise TypeError(
                "lookback must be an integer."
            )

        if lookback < 1:
            raise ValueError(
                "lookback must be greater than or equal to 1."
            )

        self.lookback = lookback

    @property
    def metadata(self) -> FactorMetadata:
        """Return metadata describing the reversal factor."""

        return FactorMetadata(
            name=f"reversal_{self.lookback}",
            family="reversal",
            description=(
                f"Negative {self.lookback}-observation "
                "trailing price return."
            ),
            higher_is_better=True,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute short-term reversal scores independently for
        each symbol.
        """

        grouped_close = df.groupby(
            "symbol",
            sort=False,
        )["close"]

        previous_price = grouped_close.shift(
            self.lookback
        )

        trailing_return = (
            df["close"] / previous_price
        ) - 1.0

        reversal_score = -trailing_return

        return reversal_score