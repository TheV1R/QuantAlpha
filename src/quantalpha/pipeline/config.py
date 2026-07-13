"""Configuration models for QuantAlpha pipelines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FactorPipelineConfig:
    """
    Configuration for the integrated factor pipeline.

    Parameters
    ----------
    align_directions : bool, default=True
        Align factor directions so that larger values represent
        stronger hypothesized alpha.

    winsorize : bool, default=True
        Apply cross-sectional winsorization.

    lower_quantile : float, default=0.01
        Lower winsorization quantile.

    upper_quantile : float, default=0.99
        Upper winsorization quantile.

    zscore : bool, default=True
        Apply cross-sectional z-score normalization.

    rank : bool, default=False
        Apply cross-sectional percentile ranking.

    zscore_ddof : int, default=0
        Degrees of freedom used for z-score standard deviation.

    rank_method : str, default="average"
        Tie-handling method for percentile ranking.
    """

    align_directions: bool = True

    winsorize: bool = True

    lower_quantile: float = 0.01
    upper_quantile: float = 0.99

    zscore: bool = True

    rank: bool = False

    zscore_ddof: int = 0

    rank_method: str = "average"

    def __post_init__(self) -> None:
        """Validate pipeline configuration."""

        boolean_fields = {
            "align_directions": self.align_directions,
            "winsorize": self.winsorize,
            "zscore": self.zscore,
            "rank": self.rank,
        }

        for field_name, value in boolean_fields.items():
            if not isinstance(value, bool):
                raise TypeError(
                    f"{field_name} must be a boolean."
                )

        if not isinstance(
            self.lower_quantile,
            (int, float),
        ):
            raise TypeError(
                "lower_quantile must be numeric."
            )

        if not isinstance(
            self.upper_quantile,
            (int, float),
        ):
            raise TypeError(
                "upper_quantile must be numeric."
            )

        if not (
            0.0
            <= self.lower_quantile
            < self.upper_quantile
            <= 1.0
        ):
            raise ValueError(
                "Quantiles must satisfy "
                "0 <= lower_quantile < "
                "upper_quantile <= 1."
            )

        if not isinstance(
            self.zscore_ddof,
            int,
        ):
            raise TypeError(
                "zscore_ddof must be an integer."
            )

        if self.zscore_ddof < 0:
            raise ValueError(
                "zscore_ddof must be greater than "
                "or equal to 0."
            )

        valid_rank_methods = {
            "average",
            "min",
            "max",
            "first",
            "dense",
        }

        if self.rank_method not in valid_rank_methods:
            raise ValueError(
                f"Unknown rank method: "
                f"{self.rank_method}."
            )