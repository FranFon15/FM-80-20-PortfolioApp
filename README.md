# Global Growth 80/20 Portfolio — Streamlit app

Optional application for the 2270 Financial Modeling group assignment (Nova SBE, Group AD).

**▶ Open the app:** https://fm-80-20-portfolioapp-p2njx6t68otnrdlzzcf677.streamlit.app/

**Moodle group:** AD

| Name | Student number |
|---|---|
| Pedro Collares Pereira | 71022 |
| Francisco Fonseca | 72576 |
| Afonso Henriques | 72986 |
| Francisco Gomes | 78008 |
| Diogo Silva | 62126 |
| Manuel Clemente | 78316 |

The app backtests a portfolio of **VT** (Vanguard Total World Stock ETF) and **AGG** (iShares Core US
Aggregate Bond ETF) and compares it with **100% VT** and a **60/40 VT/AGG** portfolio. The user can change:

- the equity weight (the rest goes to bonds),
- the rebalancing frequency (monthly, quarterly, annual or never),
- the transaction costs (basis points per unit traded),
- the start and end of the sample.

The app has four tabs:

- **Performance:** cumulative performance of $1 (all series start at 1) and a table of annualized average return,
  CAGR, volatility, Sharpe ratio, alpha, beta (not annualized), tracking error, information ratio and maximum drawdown.
- **Risk:** drawdowns, calendar-year returns and the portfolio weights over time.
- **Retirement simulation:** Monte Carlo simulation of saving for retirement (10,000 simulated lives), where the
  user can also change the yearly contribution and the starting and retirement ages.
- **Method:** data, calculations and limitations.

## Data and method

- Yahoo Finance via `yfinance`; daily prices adjusted for dividends and splits, converted to month-end.
- Simple monthly returns in USD; risk-free rate = 13-week T-bill yield (`^IRX`) of the previous month-end ÷ 12.
- The backtest starts with $1 and follows the dollars held in each fund; weights drift between rebalancing
  dates; costs = basis points × dollars traded. Benchmarks are rebalanced quarterly with no costs.
- Monte Carlo: yearly returns drawn from a normal distribution with the backtested mean and volatility, as in
  Lecture 5 (same seed, 2270, as the notebook).
- The calculations in `portfolio.py` are the same as in the group's Jupyter notebook (sections 4, 5 and 9).

## Files

- `app.py` — the Streamlit interface
- `portfolio.py` — data download, backtest, performance measures and Monte Carlo simulation
- `requirements.txt` — Python packages needed
- `.streamlit/config.toml` — colours and theme of the app

## Tests

The `tests` folder checks the calculations (backtest, performance measures, Monte Carlo against the notebook),
opens the app with different settings to make sure nothing breaks, and compares the results on real data with
Table 1 of the prospectus. GitHub runs them automatically on every pull request (see the **Actions** tab).
To run them yourself: `pip install -r requirements.txt pytest` and then `pytest`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployed app

**Live app:** https://fm-80-20-portfolioapp-p2njx6t68otnrdlzzcf677.streamlit.app/
