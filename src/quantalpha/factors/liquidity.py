"""Liquidity and volume factor implementations for QuantAlpha."""

from __future__ import annotations

import pandas as pd

from quantalpha.factors.base import BaseFactor
from quantalpha.factors.metadata import FactorMetadata


class RelativeVolumeFactor(BaseFactor):
    """
    Relative volume factor.

    Compares current volume with the average volume of the previous
    ``window`` observations.

    Parameters
    ----------
    window : int
        Number of previous observations used to estimate normal volume.
    """

    required_columns = {
        "date",
        "symbol",
        "volume",
    }

    def __init__(
        self,
        *,
        window: int,
    ) -> None:
        """Initialize the relative volume factor."""

        if not isinstance(window, int):
            raise TypeError(
                "window must be an integer."
            )

        if window < 1:
            raise ValueError(
                "window must be greater than or equal to 1."
            )

        self.window = window

    @property
    def metadata(self) -> FactorMetadata:
        """Return relative-volume factor metadata."""

        return FactorMetadata(
            name=f"relative_volume_{self.window}",
            family="liquidity",
            description=(
                f"Current volume divided by average volume over the "
                f"previous {self.window} observations."
            ),
            higher_is_better=True,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """Compute relative volume independently for each symbol."""

        historical_volume = (
            df.groupby(
                "symbol",
                sort=False,
            )["volume"]
            .shift(1)
        )

        average_volume = (
            historical_volume.groupby(
                df["symbol"],
                sort=False,
            )
            .rolling(
                window=self.window,
                min_periods=self.window,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
            .sort_index()
        )

        relative_volume = (
            df["volume"] / average_volume
        )

        return relative_volume


class VolumeAccelerationFactor(BaseFactor):
    """
    Volume acceleration factor.

    Compares recent average volume with a longer historical baseline.

    Parameters
    ----------
    recent_window : int
        Number of observations used for recent average volume.

    baseline_window : int
        Number of observations used for baseline average volume.
    """

    required_columns = {
        "date",
        "symbol",
        "volume",
    }

    def __init__(
        self,
        *,
        recent_window: int,
        baseline_window: int,
    ) -> None:
        """Initialize the volume acceleration factor."""

        if not isinstance(recent_window, int):
            raise TypeError(
                "recent_window must be an integer."
            )

        if not isinstance(baseline_window, int):
            raise TypeError(
                "baseline_window must be an integer."
            )

        if recent_window < 1:
            raise ValueError(
                "recent_window must be greater than or equal to 1."
            )

        if baseline_window < 1:
            raise ValueError(
                "baseline_window must be greater than or equal to 1."
            )

        if recent_window >= baseline_window:
            raise ValueError(
                "recent_window must be smaller than baseline_window."
            )

        self.recent_window = recent_window
        self.baseline_window = baseline_window

    @property
    def metadata(self) -> FactorMetadata:
        """Return volume-acceleration factor metadata."""

        return FactorMetadata(
            name=(
                f"volume_acceleration_"
                f"{self.recent_window}_"
                f"{self.baseline_window}"
            ),
            family="liquidity",
            description=(
                f"Recent {self.recent_window}-observation average "
                f"volume relative to the "
                f"{self.baseline_window}-observation baseline."
            ),
            higher_is_better=True,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """Compute volume acceleration independently for each symbol."""

        grouped_volume = df.groupby(
            "symbol",
            sort=False,
        )["volume"]

        recent_average = (
            grouped_volume
            .rolling(
                window=self.recent_window,
                min_periods=self.recent_window,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
            .sort_index()
        )

        baseline_average = (
            grouped_volume
            .rolling(
                window=self.baseline_window,
                min_periods=self.baseline_window,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
            .sort_index()
        )

        acceleration = (
            recent_average / baseline_average
        ) - 1.0

        return acceleration


class AmihudIlliquidityFactor(BaseFactor):
    """
    Rolling Amihud-style illiquidity factor.

    The factor estimates average absolute return per unit of traded
    value over a rolling window.

    Parameters
    ----------
    window : int
        Number of return observations in the rolling estimate.
    """

    required_columns = {
        "date",
        "symbol",
        "close",
        "volume",
    }

    def __init__(
        self,
        *,
        window: int,
    ) -> None:
        """Initialize the Amihud illiquidity factor."""

        if not isinstance(window, int):
            raise TypeError(
                "window must be an integer."
            )

        if window < 1:
            raise ValueError(
                "window must be greater than or equal to 1."
            )

        self.window = window

    @property
    def metadata(self) -> FactorMetadata:
        """Return Amihud illiquidity factor metadata."""

        return FactorMetadata(
            name=f"amihud_illiquidity_{self.window}",
            family="liquidity",
            description=(
                f"Rolling {self.window}-observation mean absolute "
                "return per unit of traded value."
            ),
            higher_is_better=False,
        )

    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """Compute rolling Amihud illiquidity by symbol."""

        returns = (
            df.groupby(
                "symbol",
                sort=False,
            )["close"]
            .pct_change(
                fill_method=None,
            )
        )

        traded_value = (
            df["close"] * df["volume"]
        )

        daily_illiquidity = (
            returns.abs() / traded_value
        )

        rolling_illiquidity = (
            daily_illiquidity.groupby(
                df["symbol"],
                sort=False,
            )
            .rolling(
                window=self.window,
                min_periods=self.window,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
            .sort_index()
        )

        return rolling_illiquidity