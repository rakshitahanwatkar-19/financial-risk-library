import numpy as np
import pandas as pd
import pytest

from finrisk import historical_var, portfolio_returns, portfolio_volatility


def test_historical_var():
    # 20 evenly spaced daily returns from -10% to +9%
    returns = pd.Series(np.linspace(-0.10, 0.09, 20))
    var_95 = historical_var(returns, confidence_level=0.95)

    assert var_95 < 0
    assert np.isclose(var_95, np.percentile(returns, 5))


def test_historical_var_invalid_inputs():
    with pytest.raises(ValueError):
        historical_var(pd.Series([], dtype=float))
    with pytest.raises(ValueError):
        historical_var(pd.Series([0.01, -0.02]), confidence_level=1.5)


def test_portfolio_returns():
    df = pd.DataFrame({
        "AAPL": [0.10, -0.05],
        "MSFT": [0.02, 0.05],
    })
    # 50% AAPL, 50% MSFT -> Day 1: 0.06, Day 2: 0.00
    port_ret = portfolio_returns(df, weights=[0.5, 0.5])

    assert np.isclose(port_ret.iloc[0], 0.06)
    assert np.isclose(port_ret.iloc[1], 0.00)


def test_portfolio_volatility_diversification():
    # Two assets moving in exact opposite directions cancel out portfolio risk
    df = pd.DataFrame({
        "Asset_A": [0.02, -0.02, 0.02, -0.02],
        "Asset_B": [-0.02, 0.02, -0.02, 0.02],
    })
    vol = portfolio_volatility(df, weights=[0.5, 0.5])

    assert np.isclose(vol, 0.0)


def test_invalid_weights_raise_error():
    df = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.01]})

    with pytest.raises(ValueError):
        portfolio_returns(df, weights=[0.7, 0.7])  # Sums to 1.4, not 1.0
    with pytest.raises(ValueError):
        portfolio_volatility(df, weights=[1.0])  # Only 1 weight for 2 columns