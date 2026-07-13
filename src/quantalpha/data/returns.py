"""Return calculation utilities for QuantAlpha."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the minimum required columns and return a copy of the
    data sorted by symbol and date.

    Parameters
    ----------
    df : pd.DataFrame
        Market data containing at least:
        date, symbol, and close.

    Returns
    -------
    pd.DataFrame
        A sorted copy of the input DataFrame.
    """

    required_columns = {
        "date",
        "symbol",
        "close",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            "Missing columns required for return calculation: "
            f"{sorted(missing_columns)}"
        )

    result = (
        df.copy()
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )

    return result


def calculate_simple_returns(
    df: pd.DataFrame,
    *,
    periods: int = 1,
    output_column: str | None = None,
) -> pd.DataFrame:
    """
    Calculate simple returns independently for each symbol.

    Formula
    -------
    return = (P_t / P_t-k) - 1

    Parameters
    ----------
    df : pd.DataFrame
        Market data containing date, symbol, and close.

    periods : int, default=1
        Number of observations between prices.

    output_column : str or None
        Optional custom name for the generated return column.

    Returns
    -------
    pd.DataFrame
        Original data with the simple-return column added.
    """

    if periods < 1:
        raise ValueError(
            "periods must be greater than or equal to 1."
        )

    result = _prepare_data(df)

    column_name = (
        output_column
        if output_column is not None
        else f"return_{periods}d"
    )

    result[column_name] = (
        result
        .groupby(
            "symbol",
            sort=False,
        )["close"]
        .pct_change(
            periods=periods,
            fill_method=None,
        )
    )

    return result


def calculate_log_returns(
    df: pd.DataFrame,
    *,
    periods: int = 1,
    output_column: str | None = None,
) -> pd.DataFrame:
    """
    Calculate logarithmic returns independently for each symbol.

    Formula
    -------
    log_return = ln(P_t / P_t-k)

    Parameters
    ----------
    df : pd.DataFrame
        Market data containing date, symbol, and close.

    periods : int, default=1
        Number of observations between prices.

    output_column : str or None
        Optional custom name for the generated column.

    Returns
    -------
    pd.DataFrame
        Original data with the log-return column added.
    """

    if periods < 1:
        raise ValueError(
            "periods must be greater than or equal to 1."
        )

    result = _prepare_data(df)

    column_name = (
        output_column
        if output_column is not None
        else f"log_return_{periods}d"
    )

    previous_close = (
        result
        .groupby(
            "symbol",
            sort=False,
        )["close"]
        .shift(periods)
    )

    result[column_name] = np.log(
        result["close"] / previous_close
    )

    return result


def calculate_trailing_returns(
    df: pd.DataFrame,
    *,
    window: int,
    output_column: str | None = None,
) -> pd.DataFrame:
    """
    Calculate trailing returns over a specified lookback window.

    Trailing returns use historical information only and are commonly
    used when constructing momentum and reversal factors.

    Formula
    -------
    trailing_return = (P_t / P_t-window) - 1

    Parameters
    ----------
    df : pd.DataFrame
        Market data containing date, symbol, and close.

    window : int
        Historical lookback window.

    output_column : str or None
        Optional custom output column name.

    Returns
    -------
    pd.DataFrame
        Original data with trailing-return values added.
    """

    if window < 1:
        raise ValueError(
            "window must be greater than or equal to 1."
        )

    result = _prepare_data(df)

    column_name = (
        output_column
        if output_column is not None
        else f"trailing_return_{window}d"
    )

    previous_price = (
        result
        .groupby(
            "symbol",
            sort=False,
        )["close"]
        .shift(window)
    )

    result[column_name] = (
        result["close"] / previous_price
    ) - 1.0

    return result


def calculate_forward_returns(
    df: pd.DataFrame,
    *,
    horizon: int,
    output_column: str | None = None,
) -> pd.DataFrame:
    """
    Calculate future returns over a specified horizon.

    Forward returns are target variables used to evaluate whether
    current factor values predict future asset returns.

    Formula
    -------
    forward_return = (P_t+h / P_t) - 1

    Parameters
    ----------
    df : pd.DataFrame
        Market data containing date, symbol, and close.

    horizon : int
        Number of future observations in the return horizon.

    output_column : str or None
        Optional custom output column name.

    Returns
    -------
    pd.DataFrame
        Original data with forward-return values added.
    """

    if horizon < 1:
        raise ValueError(
            "horizon must be greater than or equal to 1."
        )

    result = _prepare_data(df)

    column_name = (
        output_column
        if output_column is not None
        else f"forward_return_{horizon}d"
    )

    future_price = (
        result
        .groupby(
            "symbol",
            sort=False,
        )["close"]
        .shift(-horizon)
    )

    result[column_name] = (
        future_price / result["close"]
    ) - 1.0

    return result


def calculate_cumulative_returns(
    df: pd.DataFrame,
    *,
    return_column: str = "return_1d",
    output_column: str = "cumulative_return",
) -> pd.DataFrame:
    """
    Compound periodic simple returns independently for each symbol.

    Formula
    -------
    cumulative_return =
        product(1 + r_t) - 1

    Parameters
    ----------
    df : pd.DataFrame
        Data containing symbol and a periodic-return column.

    return_column : str, default="return_1d"
        Column containing periodic simple returns.

    output_column : str, default="cumulative_return"
        Name of the generated cumulative-return column.

    Returns
    -------
    pd.DataFrame
        Data with cumulative returns added.
    """

    if "symbol" not in df.columns:
        raise ValueError(
            "Missing required column: symbol"
        )

    if return_column not in df.columns:
        raise ValueError(
            f"Return column not found: {return_column}"
        )

    result = df.copy()

    gross_returns = 1.0 + result[return_column]

    result[output_column] = (
        gross_returns
        .groupby(
            result["symbol"],
            sort=False,
        )
        .cumprod()
        - 1.0
    )

    return result