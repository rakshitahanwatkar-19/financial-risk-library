from collections.abc import Sequence

import numpy as np
import pandas as pd


def _validate_weights(returns_df: pd.DataFrame, weights: Sequence[float]) -> np.ndarray:
    """Validates portfolio returns DataFrame and asset allocation weights."""
    if returns_df.empty:
        raise ValueError("Returns DataFrame cannot be empty.")

    weights_arr = np.asarray(weights, dtype=float)

    if weights_arr.ndim != 1 or len(weights_arr) != returns_df.shape[1]:
        raise ValueError("Number of weights must match the number of asset columns.")

    if not np.isclose(weights_arr.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.0.")

    return weights_arr


def historical_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
    """Calculates historical Value at Risk (VaR) at a given confidence level.

    Args:
        returns: A pandas Series of periodic returns.
        confidence_level: Confidence level between 0 and 1 (default 0.95).

    Returns:
        Historical VaR as a negative float (e.g., -0.03 for a 3% loss threshold).
    """
    if returns.empty:
        raise ValueError("Returns series cannot be empty.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be strictly between 0 and 1.")

    tail_percentile = (1 - confidence_level) * 100
    return float(np.percentile(returns, tail_percentile))


def portfolio_returns(returns_df: pd.DataFrame, weights: Sequence[float]) -> pd.Series:
    """Calculates weighted periodic returns for a multi-asset portfolio.

    Args:
        returns_df: A pandas DataFrame where each column is an asset's return series.
        weights: Allocation weights for each asset (must sum to 1.0).

    Returns:
        A pandas Series of weighted portfolio returns.
    """
    weights_arr = _validate_weights(returns_df, weights)
    return returns_df.dot(weights_arr)


def portfolio_volatility(
    returns_df: pd.DataFrame,
    weights: Sequence[float],
    periods_per_year: int = 252,
) -> float:
    """Calculates annualized portfolio volatility accounting for asset covariance.

    Args:
        returns_df: A pandas DataFrame where each column is an asset's return series.
        weights: Allocation weights for each asset (must sum to 1.0).
        periods_per_year: Number of trading periods in a year (default 252).

    Returns:
        Annualized portfolio volatility as a float.
    """
    weights_arr = _validate_weights(returns_df, weights)
    cov_matrix = returns_df.cov() * periods_per_year
    portfolio_variance = float(weights_arr.T @ cov_matrix.to_numpy() @ weights_arr)
    return float(np.sqrt(portfolio_variance))