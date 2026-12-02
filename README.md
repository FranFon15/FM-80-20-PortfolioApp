# Global Growth 80/20 Portfolio — Streamlit app

Optional application for the 2270 Financial Modeling group assignment (Nova SBE, Group AD).

The app backtests a portfolio of **VT** (Vanguard Total World Stock ETF) and **AGG** (iShares Core US
Aggregate Bond ETF) and compares it with **100% VT** and a **60/40 VT/AGG** portfolio. The user can change:

- the equity weight (the rest goes to bonds),
- the rebalancing frequency (monthly, quarterly, annual or never),
- the transaction costs (basis points per unit traded),
- the start and end of the sample.

The app shows the cumulative performance of $1 (all series start at 1) and a table of annualized average
return, CAGR, volatility, Sharpe ratio, alpha, beta (not annualized), tracking error, information ratio and
maximum drawdown.

## Data and method

- Yahoo Finance via `yfinance`; daily prices adjusted for dividends and splits, converted to month-end.
- Simple monthly returns in USD; risk-free rate = 13-week T-bill yield (`^IRX`) of the previous month-end ÷ 12.
- The backtest starts with $1 and follows the dollars held in each fund; weights drift between rebalancing
  dates; costs = basis points × dollars traded. Benchmarks are rebalanced quarterly with no costs.
- The calculations in `portfolio.py` are the same as in the group's Jupyter notebook (sections 4 and 5).

## Files

- `app.py` — the Streamlit interface
- `portfolio.py` — data download, backtest and performance measures
- `requirements.txt` — Python packages needed

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployed app

[Add the Streamlit Community Cloud link here]
