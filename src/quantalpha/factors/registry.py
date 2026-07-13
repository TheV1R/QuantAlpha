"""Factor registry for QuantAlpha."""

from __future__ import annotations

from quantalpha.factors.base import BaseFactor


class FactorRegistry:
    """
    Registry for storing and retrieving factor instances.
    """

    def __init__(self) -> None:
        self._factors: dict[str, BaseFactor] = {}

    def register(
        self,
        factor: BaseFactor,
    ) -> None:
        """Register a factor instance."""

        if factor.name in self._factors:
            raise ValueError(
                f"Factor already registered: {factor.name}"
            )

        self._factors[factor.name] = factor

    def get(
        self,
        name: str,
    ) -> BaseFactor:
        """Retrieve a factor by name."""

        if name not in self._factors:
            raise KeyError(
                f"Unknown factor: {name}"
            )

        return self._factors[name]

    def list_factors(self) -> list[str]:
        """Return registered factor names."""

        return sorted(self._factors.keys())

    def __len__(self) -> int:
        """Return the number of registered factors."""

        return len(self._factors)

