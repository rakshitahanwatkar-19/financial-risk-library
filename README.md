# Financial Risk Library (`finrisk`)

`finrisk` is a lightweight Python library for calculating common single-asset and
multi-asset portfolio risk metrics from price and return data. It uses pandas
Series/DataFrames for inputs and NumPy for numerical calculations.

The project is intended for learning, research, and analysis workflows. Its
outputs are estimates based on the data and assumptions supplied by the user;
they are not financial advice or a guarantee of future performance.

## Features

### Single-asset metrics

- `calculate_returns(prices)` calculates simple periodic percentage returns
  from a chronological price Series and drops the initial missing value.
- `annualized_volatility(returns, periods_per_year=252)` scales the sample
  standard deviation of periodic returns by the square root of the number of
  periods per year.
- `sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=252)` calculates
  an annualized Sharpe ratio using an annual risk-free rate.
- `max_drawdown(prices)` returns the worst peak-to-trough drawdown as a
  negative fraction (for example, `-0.25` represents a 25% decline).

### Portfolio and tail-risk metrics

- `historical_var(returns, confidence_level=0.95)` returns the historical
  lower-tail return quantile for the requested confidence level.
- `portfolio_returns(returns_df, weights)` calculates weighted periodic
  portfolio returns.
- `portfolio_volatility(returns_df, weights, periods_per_year=252)` calculates
  annualized portfolio volatility using the return covariance matrix.

Portfolio weights must have one value per asset column and sum to `1.0`.
Periods per year defaults to 252, a common assumption for daily trading data;
choose a value appropriate to the frequency of your data.

## Requirements

- Python 3.9 or newer
- NumPy 1.24 or newer
- pandas 2.0 or newer

## Installation

Clone the repository and install the package with its development dependency:

```bash
git clone https://github.com/rakshitahanwatkar-19/financial-risk-library.git
cd financial-risk-library
python -m pip install -e ".[dev]"
```

## Quick start

```python
import pandas as pd

from finrisk import (
    annualized_volatility,
    calculate_returns,
    historical_var,
    max_drawdown,
    portfolio_returns,
    portfolio_volatility,
    sharpe_ratio,
)

prices = pd.Series([100.0, 104.0, 101.0, 108.0, 103.0, 112.0])
returns = calculate_returns(prices)

print("Returns:")
print(returns)
print("Annualized volatility:", annualized_volatility(returns))
print("Sharpe ratio:", sharpe_ratio(returns, risk_free_rate=0.04))
print("Maximum drawdown:", max_drawdown(prices))
print("95% historical VaR return:", historical_var(returns, 0.95))

asset_returns = pd.DataFrame(
    {
        "Asset A": [0.02, -0.01, 0.03, 0.01],
        "Asset B": [0.01, 0.02, -0.01, 0.02],
    }
)
weights = [0.6, 0.4]

print("Portfolio returns:")
print(portfolio_returns(asset_returns, weights))
print("Portfolio volatility:", portfolio_volatility(asset_returns, weights))
```

## Development and tests

Install the package and development dependencies in an isolated environment:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The test suite covers the single-asset metrics, historical VaR, portfolio
calculations, and invalid input handling. GitHub Actions runs the tests on
pushes and pull requests targeting `main`.

## Project layout

```text
finrisk/                  Library source code
tests/                    Automated tests
.github/workflows/        GitHub Actions workflow
pyproject.toml            Package metadata and dependencies
```

## Contributions

Open contributions are welcome. Please open an issue to discuss a substantial
change, and submit a pull request with focused changes and relevant tests.

## Ownership and attribution

The project identifier and source code in this repository belong to
[@rakshitahanwatkar-19](https://github.com/rakshitahanwatkar-19). Anyone
wishing to reuse, adapt, or redistribute this project must credit the owner
and link back to this repository.

No license has been added. Public availability does not grant permission to
reuse or redistribute the code; please contact the owner to request permission.
Open contributions are welcome, and contributions do not remove the
attribution requirement.
