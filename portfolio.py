"""Calculations for the 80/20 VT/AGG app.

The backtest, the performance measures and the Monte Carlo simulation are the same as in the
group notebook (sections 4, 5 and 9), so the app and the notebook give the same numbers.
"""
import numpy as np
import pandas as pd
import yfinance as yf

PERIODS_PER_YEAR = 12          # monthly data
STOCKS, BONDS = "VT", "AGG"
RF_TICKER = "^IRX"             # 13-week US Treasury bill yield


def load_data(start, end):
    """Downloads adjusted daily prices from Yahoo Finance and returns
    month-end prices of VT and AGG and the monthly risk-free rate."""
    end_plus = pd.Timestamp(end) + pd.Timedelta(days=1)       # yfinance excludes the end date
    prices_d = yf.download([STOCKS, BONDS], start=start, end=end_plus,
                           auto_adjust=True, progress=False)["Close"]
    prices_m = prices_d[[STOCKS, BONDS]].resample("ME").last().dropna(how="any")

    rf_d = yf.download(RF_TICKER, start=start, end=end_plus,
                       auto_adjust=False, progress=False)["Close"].squeeze()
    # rate known at the start of each month: previous month-end yield / 100 / 12
    rf_m = (rf_d.resample("ME").last() / 100 / PERIODS_PER_YEAR).shift(1)
    return prices_m, rf_m


def is_rebalance_date(date, freq):
    """True if we rebalance at the end of this month."""
    if freq == "M":
        return True
    if freq == "Q":
        return date.month in (3, 6, 9, 12)
    if freq == "A":
        return date.month == 12
    return False            # None = buy-and-hold, never rebalance


def backtest(returns, weights, rebalance, tc_bps=0.0, initial_cost=True):
    """Starts with $1 and follows the dollars held in each asset, month by month
    (same logic as the notebook). `weights` is a dict of fixed target weights.
    Returns (table with the monthly net return, cost and turnover,
             weights held at the start of each month)."""
    tc = tc_bps / 10_000
    assets = list(weights)
    returns = returns[assets]
    w_target = pd.Series(weights, dtype=float)[assets]
    dates = returns.index

    value = 1.0
    first_cost = tc * value if initial_cost else 0.0
    holdings = w_target * (value - first_cost)

    rows, held = [], []
    for k in range(len(dates)):
        date = dates[k]
        r = returns.loc[date]
        start_value = holdings.sum()
        held.append(holdings / start_value)
        holdings = holdings * (1 + r)            # weights drift with prices
        end_value = holdings.sum()

        traded = 0.0
        cost = 0.0
        if is_rebalance_date(date, rebalance) and k < len(dates) - 1:
            traded = (w_target * end_value - holdings).abs().sum()
            cost = tc * traded
            holdings = w_target * (end_value - cost)

        previous_value = value if k == 0 else start_value
        net = holdings.sum() / previous_value - 1
        cost_share = cost / end_value + (first_cost / value if k == 0 else 0.0)
        rows.append({"net": net, "cost": cost_share, "turnover": traded / end_value})

    return pd.DataFrame(rows, index=dates), pd.DataFrame(held, index=dates)


def performance(r, rb, rf, ppy=PERIODS_PER_YEAR):
    """Same measures as the notebook (section 5). rb = benchmark returns."""
    ex = r - rf
    exb = rb - rf
    active = r - rb
    beta = ex.cov(exb) / exb.var()
    alpha = ex.mean() - beta * exb.mean()
    cum = (1 + r).cumprod()
    peak = np.maximum(cum.cummax(), 1.0)
    dd = cum / peak - 1
    same = not active.std() > 0                  # benchmark against itself
    return pd.Series({
        "Annualized average return": r.mean() * ppy,
        "CAGR": cum.iloc[-1] ** (ppy / len(r)) - 1,
        "Annualized volatility": r.std() * np.sqrt(ppy),
        "Sharpe ratio": ex.mean() / ex.std() * np.sqrt(ppy),
        "Annualized alpha": np.nan if same else alpha * ppy,
        "Beta": beta,
        "Annualized tracking error": np.nan if same else active.std() * np.sqrt(ppy),
        "Information ratio": np.nan if same else active.mean() / active.std() * np.sqrt(ppy),
        "Maximum drawdown": dd.min(),
    })


def cumulative(r, start_date):
    """Value of $1 invested at `start_date` (series starts at 1)."""
    c = (1 + r).cumprod()
    return pd.concat([pd.DataFrame(1.0, index=[start_date], columns=c.columns), c])


def drawdowns(cum):
    """Fall from the previous peak (0 at a new high)."""
    return cum / cum.cummax() - 1


def calendar_year_returns(R):
    """Compounds the monthly returns of each calendar year."""
    return (1 + R).groupby(R.index.year).prod() - 1


def simulate_retirement(mu, sigma, contribution, years, n_sim=10_000, seed=2270):
    """Monte Carlo as in the notebook (section 9) and Lecture 5:
    W_t = (W_{t-1} + contribution) * (1 + r_t), r_t ~ N(mu, sigma), independent each year.
    Vectorized version of the notebook loop: same random numbers, same result.
    Returns a matrix of wealth at the end of each year (n_sim rows, `years` columns)."""
    rng = np.random.RandomState(seed)
    r = rng.normal(mu, sigma, (n_sim, years))
    paths = np.zeros((n_sim, years))
    wealth = np.zeros(n_sim)
    for t in range(years):
        wealth = (wealth + contribution) * (1 + r[:, t])
        paths[:, t] = wealth
    return paths


def deterministic_path(mu, contribution, years):
    """Same plan, but the portfolio earns exactly mu every year."""
    det = np.zeros(years)
    wealth = 0.0
    for t in range(years):
        wealth = (wealth + contribution) * (1 + mu)
        det[t] = wealth
    return det


def savings_plan(r, monthly):
    """Historical savings plan: `monthly` dollars invested at the start of every month, then the
    month's return is earned. Returns (portfolio value, total paid in) at the end of each month."""
    value, paid = 0.0, 0.0
    values, paid_in = [], []
    for ret in r:
        value = (value + monthly) * (1 + ret)
        paid += monthly
        values.append(value)
        paid_in.append(paid)
    return pd.Series(values, index=r.index), pd.Series(paid_in, index=r.index)


def end_weights(weights, last_returns):
    """Weights at the end of the sample: the weights held in the last month, after that month's drift."""
    dollars = weights.iloc[-1] * (1 + last_returns[weights.columns])
    return dollars / dollars.sum()
