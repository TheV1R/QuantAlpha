"""Cross-sectional factor transformations for QuantAlpha."""

from __future__ import annotations

import pandas as pd

from quantalpha.transforms.validation import (
    validate_factor_panel,
)


GROUP_COLUMNS = [
    "date",
    "factor_name",
]


def winsorize_cross_section(
    df: pd.DataFrame,
    *,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """
    Winsorize factor values independently within each date-factor
    cross-section.

    Values below the lower quantile are clipped to the lower
    quantile value. Values above the upper quantile are clipped
    to the upper quantile value.

    Parameters
    ----------
    df : pandas.DataFrame
        Canonical factor panel.

    lower_quantile : float, default=0.01
        Lower clipping quantile.

    upper_quantile : float, default=0.99
        Upper clipping quantile.

    Returns
    -------
    pandas.DataFrame
        Factor panel with winsorized factor values.
    """

    validate_factor_panel(df)

    if not isinstance(
        lower_quantile,
        (int, float),
    ):
        raise TypeError(
            "lower_quantile must be numeric."
        )

    if not isinstance(
        upper_quantile,
        (int, float),
    ):
        raise TypeError(
            "upper_quantile must be numeric."
        )

    if not 0.0 <= lower_quantile < 1.0:
        raise ValueError(
            "lower_quantile must satisfy "
            "0 <= lower_quantile < 1."
        )

    if not 0.0 < upper_quantile <= 1.0:
        raise ValueError(
            "upper_quantile must satisfy "
            "0 < upper_quantile <= 1."
        )

    if lower_quantile >= upper_quantile:
        raise ValueError(
            "lower_quantile must be smaller than "
            "upper_quantile."
        )

    result = df.copy()

    grouped_values = result.groupby(
        GROUP_COLUMNS,
        sort=False,
    )["factor_value"]

    lower_bounds = grouped_values.transform(
        lambda values: values.quantile(
            lower_quantile
        )
    )

    upper_bounds = grouped_values.transform(
        lambda values: values.quantile(
            upper_quantile
        )
    )

    result["factor_value"] = (
        result["factor_value"]
        .clip(
            lower=lower_bounds,
            upper=upper_bounds,
        )
    )

    return result


def zscore_cross_section(
    df: pd.DataFrame,
    *,
    ddof: int = 0,
) -> pd.DataFrame:
    """
    Standardize factor values independently within each date-factor
    cross-section.

    The transformation is:

        z = (x - mean) / standard_deviation

    Constant cross-sections are assigned a z-score of zero for all
    non-missing observations.

    Parameters
    ----------
    df : pandas.DataFrame
        Canonical factor panel.

    ddof : int, default=0
        Delta degrees of freedom used in standard-deviation
        calculation.

    Returns
    -------
    pandas.DataFrame
        Factor panel containing cross-sectional z-scores.
    """

    validate_factor_panel(df)

    if not isinstance(ddof, int):
        raise TypeError(
            "ddof must be an integer."
        )

    if ddof < 0:
        raise ValueError(
            "ddof must be greater than or equal to 0."
        )

    result = df.copy()

    grouped_values = result.groupby(
        GROUP_COLUMNS,
        sort=False,
    )["factor_value"]

    means = grouped_values.transform(
        "mean"
    )

    standard_deviations = grouped_values.transform(
        lambda values: values.std(
            ddof=ddof
        )
    )

    zscores = (
        result["factor_value"] - means
    ) / standard_deviations

    constant_mask = (
        standard_deviations == 0
    )

    zscores = zscores.mask(
        constant_mask
        & result["factor_value"].notna(),
        0.0,
    )

    result["factor_value"] = zscores

    return result


def rank_cross_section(
    df: pd.DataFrame,
    *,
    method: str = "average",
) -> pd.DataFrame:
    """
    Convert factor values to percentile ranks independently within
    each date-factor cross-section.

    Percentile ranks lie in the interval:

        0 < rank <= 1

    Parameters
    ----------
    df : pandas.DataFrame
        Canonical factor panel.

    method : str, default="average"
        Tie-handling method passed to pandas rank.

    Returns
    -------
    pandas.DataFrame
        Factor panel containing percentile-ranked values.
    """

    validate_factor_panel(df)

    valid_methods = {
        "average",
        "min",
        "max",
        "first",
        "dense",
    }

    if method not in valid_methods:
        raise ValueError(
            f"Unknown ranking method: {method}. "
            f"Expected one of {sorted(valid_methods)}."
        )

    result = df.copy()

    result["factor_value"] = (
        result.groupby(
            GROUP_COLUMNS,
            sort=False,
        )["factor_value"]
        .rank(
            method=method,
            pct=True,
        )
    )

    return result


def align_factor_direction(
    df: pd.DataFrame,
    *,
    higher_is_better: bool,
) -> pd.DataFrame:
    """
    Align factor values so that larger values represent stronger
    hypothesized alpha.

    Factors already oriented in the desired direction are returned
    unchanged. Factors where lower raw values are preferred are
    multiplied by -1.

    Parameters
    ----------
    df : pandas.DataFrame
        Canonical factor panel.

    higher_is_better : bool
        Natural direction of the raw factor.

    Returns
    -------
    pandas.DataFrame
        Direction-aligned factor panel.
    """

    validate_factor_panel(df)

    if not isinstance(
        higher_is_better,
        bool,
    ):
        raise TypeError(
            "higher_is_better must be a boolean."
        )

    result = df.copy()

    if not higher_is_better:
        result["factor_value"] = (
            -result["factor_value"]
        )

    return result