import numpy as np
import pandas as pd
import pytest

from finrisk import (
    annualized_volatility,
    calculate_returns,
    max_drawdown,
    sharpe_ratio,
)


def test_calculate_returns():
    prices = pd.Series([100.0, 110.0, 99.0])
    returns = calculate_returns(prices)

    assert len(returns) == 2
    assert np.isclose(returns.iloc[0], 0.10)
    assert np.isclose(returns.iloc[1], -0.10)


def test_calculate_returns_invalid_input():
    with pytest.raises(ValueError):
        calculate_returns(pd.Series([100.0]))


def test_max_drawdown():
    prices = pd.Series([100.0, 120.0, 90.0, 110.0])
    dd = max_drawdown(prices)

    assert np.isclose(dd, -0.25)


def test_annualized_volatility_and_sharpe():
    # Identical daily returns -> standard deviation (volatility) is 0
    flat_returns = pd.Series([0.01, 0.01, 0.01])
    assert annualized_volatility(flat_returns) == 0.0
    assert sharpe_ratio(flat_returns) == 0.0

    # Normal varying returns
    returns = pd.Series([0.01, -0.02, 0.03, 0.01])
    vol = annualized_volatility(returns, periods_per_year=252)
    sharpe = sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=252)

    assert vol > 0
    assert isinstance(sharpe, float)


def test_empty_series_raises_errors():
    empty = pd.Series([], dtype=float)
    with pytest.raises(ValueError):
        annualized_volatility(empty)
    with pytest.raises(ValueError):
        sharpe_ratio(empty)
    with pytest.raises(ValueError):
        max_drawdown(empty)