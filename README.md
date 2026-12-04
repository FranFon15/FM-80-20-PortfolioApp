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
Aggregate Bond ETF) for a 25-year-old US investor saving for retirement, and compares it with **100% VT** and a
**60/40 VT/AGG** portfolio. The user can change:

- the equity weight (the rest goes to bonds),
- the rebalancing frequency (monthly, quarterly, annual or never),
- the transaction costs (basis points per unit traded),
- the sample period (month-ends, with quick buttons for the last 15, 10 and 5 years),
- the initial investment, the monthly savings and the retirement-simulation inputs.

The **Reset** button puts every setting back to the group's strategy (80/20, quarterly, 10 bps, full sample).

The app has six tabs:

- **Strategy:** who the portfolio is for, what it holds and why, and the target vs current allocation.
- **Performance:** cumulative performance (growth of $1, all series start at 1, or the value of the user's
  investment), the table of annualized average return, CAGR, volatility, Sharpe ratio, alpha, beta (not annualized),
  tracking error, information ratio and maximum drawdown, plain-language explanations of every measure, and a
  rebalancing × transaction costs table (as Table 3 of the prospectus).
- **Risk:** drawdowns, calendar-year returns (green gain, red loss) and the portfolio weights over time.
- **Savings plan:** a monthly savings plan on the real backtested history (e.g. $625 a month since 2008).
- **Retirement simulation:** Monte Carlo simulation of saving for retirement (10,000 simulated lives).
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
- `portfolio.py` — data download, backtest, performance measures, savings plan and Monte Carlo simulation
- `requirements.txt` — Python packages needed
- `tests/` — automatic tests (run by GitHub on every push)
- `preview/screenshots.py` — screenshots of every tab, taken by GitHub on every branch before merging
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
