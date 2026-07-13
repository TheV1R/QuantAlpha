"""Price-location factor implementations for QuantAlpha."""

from __future__ import annotations

import pandas as pd

from quantalpha.factors.base import BaseFactor
from quantalpha.factors.metadata import FactorMetadata


class HighProximityFactor(BaseFactor):
    """
    Rolling high-proximity factor.

    Measures the current closing price relative to the highest closing
    price observed over a rolling lookback window.

    The factor is defined as:

        current close / rolling maximum close

    Values close to 1 indicate that the asset is trading near its
    rolling historical high.

    Parameters
    ----------
    window : int
        Number of observations used to calculate the rolling high.

    Examples
    --------
    Approximate one-year high proximity for daily data:

        HighProximityFactor(window=252)

    Medium-horizon high proximity:

        HighProximityFactor(window=60)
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
    ) -> None:
        """Initialize the high-proximity factor."""

        if not isinstance(window, int):
            raise TypeError(
                "window must be an integer."
            )

        if window < 2:
            raise ValueError(
                "window must be greater than or equal to 2."
            )

        self.window = window

    @property
    def metadata(self) -> FactorMetadata:
        """Return metadata describing the high-proximity factor."""

        return FactorMetadata(
            name=f"high_proximity_{self.window}",
            family="price_location",
            description=(
                f"Current closing price relative to the maximum "
                f"closing price over {self.window} observations."
            ),
            higher_is_better=True,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute rolling high proximity independently for each symbol.
        """

        rolling_high = (
            df.groupby(
                "symbol",
                sort=False,
            )["close"]
            .rolling(
                window=self.window,
                min_periods=self.window,
            )
            .max()
            .reset_index(
                level=0,
                drop=True,
            )
            .sort_index()
        )

        high_proximity = (
            df["close"] / rolling_high
        )

        return high_proximity