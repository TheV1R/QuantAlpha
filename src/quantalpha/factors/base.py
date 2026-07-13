"""Base abstractions for QuantAlpha factors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from quantalpha.factors.metadata import FactorMetadata


FACTOR_OUTPUT_COLUMNS = [
    "date",
    "symbol",
    "factor_name",
    "factor_value",
]


class BaseFactor(ABC):
    """
    Abstract base class for all QuantAlpha factors.

    Every factor must provide metadata and implement raw factor
    calculation through the _compute_raw method.
    """

    required_columns: set[str] = {
        "date",
        "symbol",
    }

    @property
    @abstractmethod
    def metadata(self) -> FactorMetadata:
        """Return descriptive metadata for the factor."""

    @abstractmethod
    def _compute_raw(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute raw factor values.

        The returned Series must align with the input DataFrame.
        """

    @property
    def name(self) -> str:
        """Return the unique factor name."""

        return self.metadata.name

    def validate_input(
        self,
        df: pd.DataFrame,
    ) -> None:
        """Validate columns required by the factor."""

        missing_columns = (
            self.required_columns - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Factor '{self.name}' requires missing columns: "
                f"{sorted(missing_columns)}"
            )

    def compute(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute the factor and return the canonical factor format.
        """

        self.validate_input(df)

        working_data = (
            df.copy()
            .sort_values(["symbol", "date"])
            .reset_index(drop=True)
        )

        factor_values = self._compute_raw(
            working_data
        )

        if len(factor_values) != len(working_data):
            raise ValueError(
                f"Factor '{self.name}' returned "
                f"{len(factor_values)} values for "
                f"{len(working_data)} observations."
            )

        result = working_data[
            [
                "date",
                "symbol",
            ]
        ].copy()

        result["factor_name"] = self.name

        result["factor_value"] = (
            factor_values.to_numpy()
        )

        return result[FACTOR_OUTPUT_COLUMNS]