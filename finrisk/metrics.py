import numpy as np
import pandas as pd


def calculate_returns(prices: pd.Series) -> pd.Series:
    """Calculates simple percentage returns from a price series.

    Args:
        prices: A pandas Series of asset prices ordered chronologically.

    Returns:
        A pandas Series of periodic percentage returns with NaN dropped.

    Raises:
        ValueError: If the price series has fewer than 2 data points.
    """
    if len(prices) < 2:
        raise ValueError("Price series must contain at least 2 data points.")
    return prices.pct_change().dropna()


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Calculates annualized volatility (standard deviation of returns).

    Args:
        returns: A pandas Series of periodic returns.
        periods_per_year: Number of trading periods in a year (default 252 for daily).

    Returns:
        Annualized volatility as a float.
    """
    if returns.empty:
        raise ValueError("Returns series cannot be empty.")
    return float(returns.std() * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculates the annualized Sharpe Ratio.

    Args:
        returns: A pandas Series of periodic returns.
        risk_free_rate: Annual risk-free rate as a decimal (e.g., 0.04 for 4%).
        periods_per_year: Number of trading periods in a year (default 252).

    Returns:
        Annualized Sharpe Ratio as a float.
    """
    if returns.empty:
        raise ValueError("Returns series cannot be empty.")

    excess_return = (returns.mean() * periods_per_year) - risk_free_rate
    vol = annualized_volatility(returns, periods_per_year)

    if vol == 0:
        return 0.0
    return float(excess_return / vol)


def max_drawdown(prices: pd.Series) -> float:
    """Calculates the Maximum Drawdown (worst peak-to-trough drop).

    Args:
        prices: A pandas Series of asset prices.

    Returns:
        Maximum drawdown as a negative float (e.g., -0.25 for a 25% drop).
    """
    if prices.empty:
        raise ValueError("Price series cannot be empty.")

    cumulative_max = prices.cummax()
    drawdown = (prices - cumulative_max) / cumulative_max
    return float(drawdown.min())