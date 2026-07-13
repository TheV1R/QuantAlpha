"""Integrated factor research pipeline for QuantAlpha."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from quantalpha.factors.base import BaseFactor
from quantalpha.pipeline.config import (
    FactorPipelineConfig,
)
from quantalpha.transforms import (
    align_factor_direction,
    rank_cross_section,
    winsorize_cross_section,
    zscore_cross_section,
)


class FactorPipeline:
    """
    Integrated pipeline for factor computation and transformation.

    The pipeline:

    1. Computes all configured factors.
    2. Concatenates them into a canonical long-form panel.
    3. Optionally aligns factor directions using metadata.
    4. Optionally applies cross-sectional winsorization.
    5. Optionally applies z-score normalization.
    6. Optionally applies percentile ranking.

    Parameters
    ----------
    factors : Sequence[BaseFactor]
        Factor instances to compute.

    config : FactorPipelineConfig, optional
        Pipeline transformation configuration.
    """

    def __init__(
        self,
        *,
        factors: Sequence[BaseFactor],
        config: FactorPipelineConfig | None = None,
    ) -> None:
        """Initialize the factor pipeline."""

        if not factors:
            raise ValueError(
                "FactorPipeline requires at least one factor."
            )

        invalid_factors = [
            factor
            for factor in factors
            if not isinstance(factor, BaseFactor)
        ]

        if invalid_factors:
            raise TypeError(
                "All pipeline factors must inherit from BaseFactor."
            )

        factor_names = [
            factor.name
            for factor in factors
        ]

        duplicate_names = {
            name
            for name in factor_names
            if factor_names.count(name) > 1
        }

        if duplicate_names:
            raise ValueError(
                "Duplicate factor names are not allowed: "
                f"{sorted(duplicate_names)}"
            )

        if config is not None and not isinstance(
            config,
            FactorPipelineConfig,
        ):
            raise TypeError(
                "config must be a FactorPipelineConfig instance."
            )

        self._factors = tuple(factors)

        self.config = (
            config
            if config is not None
            else FactorPipelineConfig()
        )

        self._factor_map = {
            factor.name: factor
            for factor in self._factors
        }

    @property
    def factors(
        self,
    ) -> tuple[BaseFactor, ...]:
        """Return configured factor instances."""

        return self._factors

    @property
    def factor_names(
        self,
    ) -> list[str]:
        """Return configured factor names."""

        return [
            factor.name
            for factor in self._factors
        ]

    def compute_factors(
        self,
        market_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute all factors and return one combined factor panel.
        """

        factor_panels = [
            factor.compute(market_data)
            for factor in self._factors
        ]

        combined = pd.concat(
            factor_panels,
            ignore_index=True,
        )

        return combined

    def align_directions(
        self,
        factor_panel: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Align factor direction independently using factor metadata.
        """

        aligned_panels = []

        for factor_name, panel in factor_panel.groupby(
            "factor_name",
            sort=False,
        ):
            factor = self._factor_map[
                factor_name
            ]

            aligned = align_factor_direction(
                panel,
                higher_is_better=(
                    factor.metadata.higher_is_better
                ),
            )

            aligned_panels.append(
                aligned
            )

        result = pd.concat(
            aligned_panels,
            ignore_index=True,
        )

        return result

    def transform_factors(
        self,
        factor_panel: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply configured transformations to a factor panel.
        """

        result = factor_panel.copy()

        if self.config.align_directions:
            result = self.align_directions(
                result
            )

        if self.config.winsorize:
            result = winsorize_cross_section(
                result,
                lower_quantile=(
                    self.config.lower_quantile
                ),
                upper_quantile=(
                    self.config.upper_quantile
                ),
            )

        if self.config.zscore:
            result = zscore_cross_section(
                result,
                ddof=self.config.zscore_ddof,
            )

        if self.config.rank:
            result = rank_cross_section(
                result,
                method=self.config.rank_method,
            )

        return result

    def run(
        self,
        market_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Execute the complete factor research pipeline.
        """

        raw_factors = self.compute_factors(
            market_data
        )

        transformed_factors = self.transform_factors(
            raw_factors
        )

        result = transformed_factors.sort_values(
            [
                "date",
                "factor_name",
                "symbol",
            ]
        ).reset_index(
            drop=True
        )

        return result