"""Calculations for the 80/20 VT/AGG app.

The backtest and the performance measures are the same as in the group notebook
(sections 4 and 5), so the app and the notebook give the same numbers.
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
    Returns a table with the monthly net return, cost and turnover."""
    tc = tc_bps / 10_000
    assets = list(weights)
    returns = returns[assets]
    w_target = pd.Series(weights, dtype=float)[assets]
    dates = returns.index

    value = 1.0
    first_cost = tc * value if initial_cost else 0.0
    holdings = w_target * (value - first_cost)

    rows = []
    for k in range(len(dates)):
        date = dates[k]
        r = returns.loc[date]
        start_value = holdings.sum()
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

    return pd.DataFrame(rows, index=dates)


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
    ir = active.mean() / active.std() * np.sqrt(ppy) if active.std() > 0 else np.nan
    te = active.std() * np.sqrt(ppy) if active.std() > 0 else np.nan
    return pd.Series({
        "Annualized average return": r.mean() * ppy,
        "CAGR": cum.iloc[-1] ** (ppy / len(r)) - 1,
        "Annualized volatility": r.std() * np.sqrt(ppy),
        "Sharpe ratio": ex.mean() / ex.std() * np.sqrt(ppy),
        "Annualized alpha": alpha * ppy if active.std() > 0 else np.nan,
        "Beta": beta,
        "Annualized tracking error": te,
        "Information ratio": ir,
        "Maximum drawdown": dd.min(),
    })
