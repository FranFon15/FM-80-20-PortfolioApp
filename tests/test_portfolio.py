"""Tests of the calculations in portfolio.py (backtest, performance measures, Monte Carlo)."""
import numpy as np
import pandas as pd
import pytest

from portfolio import (backtest, calendar_year_returns, cumulative, deterministic_path, drawdowns,
                       is_rebalance_date, performance, simulate_retirement)


def test_rebalance_dates():
    march, may, december = pd.Timestamp("2020-03-31"), pd.Timestamp("2020-05-31"), pd.Timestamp("2020-12-31")
    assert is_rebalance_date(may, "M")
    assert is_rebalance_date(march, "Q") and not is_rebalance_date(may, "Q")
    assert is_rebalance_date(december, "A") and not is_rebalance_date(march, "A")
    assert not is_rebalance_date(december, None)


def test_monthly_rebalancing_without_costs_equals_fixed_weights(returns):
    out, _ = backtest(returns, {"VT": 0.8, "AGG": 0.2}, "M", 0.0, initial_cost=False)
    expected = 0.8 * returns["VT"] + 0.2 * returns["AGG"]
    assert np.allclose(out["net"], expected)


def test_single_asset_portfolio_equals_the_asset(returns):
    out, _ = backtest(returns, {"VT": 1.0}, "Q", 0.0, initial_cost=False)
    assert np.allclose(out["net"], returns["VT"])
    assert out["turnover"].abs().max() < 1e-12          # nothing to rebalance


def test_buy_and_hold_never_trades_and_weights_drift(returns):
    out, weights = backtest(returns, {"VT": 0.8, "AGG": 0.2}, None, 10.0)
    assert (out["turnover"] == 0).all()
    assert abs(weights["VT"].iloc[0] - 0.8) < 1e-12      # starts at the target
    assert abs(weights["VT"].iloc[-1] - 0.8) > 0.01      # then drifts with prices
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_quarterly_rebalancing_resets_weights(returns):
    _, weights = backtest(returns, {"VT": 0.8, "AGG": 0.2}, "Q", 10.0)
    after_quarter_end = weights.index[1:][weights.index[:-1].month.isin([3, 6, 9, 12])]
    assert np.allclose(weights.loc[after_quarter_end, "VT"], 0.8)


def test_costs_reduce_returns_and_match_turnover(returns):
    free, _ = backtest(returns, {"VT": 0.8, "AGG": 0.2}, "Q", 0.0, initial_cost=False)
    costly, _ = backtest(returns, {"VT": 0.8, "AGG": 0.2}, "Q", 50.0, initial_cost=True)
    assert (1 + costly["net"]).prod() < (1 + free["net"]).prod()
    # first month pays the cost of buying the whole portfolio: 50 bps of $1
    assert abs(costly["cost"].iloc[0] - 0.005) < 1e-4
    # later months: cost = 50 bps x share of the portfolio traded
    later = costly.iloc[1:]
    assert np.allclose(later["cost"], 0.005 * later["turnover"])


def test_performance_measures(returns):
    rf = pd.Series(0.001, index=returns.index)
    vt, _ = backtest(returns, {"VT": 1.0}, "Q", 0.0, False)
    p8020, _ = backtest(returns, {"VT": 0.8, "AGG": 0.2}, "M", 0.0, False)
    perf = performance(p8020["net"], vt["net"], rf)
    r = p8020["net"]
    assert abs(perf["Annualized average return"] - r.mean() * 12) < 1e-12
    assert abs(perf["Annualized volatility"] - r.std() * np.sqrt(12)) < 1e-12
    assert abs(perf["Sharpe ratio"] - (r - rf).mean() / (r - rf).std() * np.sqrt(12)) < 1e-12
    assert 0.6 < perf["Beta"] < 1.0                        # less risky than 100% stocks
    assert perf["Maximum drawdown"] <= 0
    assert perf["CAGR"] < perf["Annualized average return"]   # volatility lowers compound growth
    # beta against itself is 1 and the relative measures are not defined
    self_perf = performance(vt["net"], vt["net"], rf)
    assert abs(self_perf["Beta"] - 1) < 1e-12
    assert np.isnan(self_perf["Information ratio"]) and np.isnan(self_perf["Annualized alpha"])


def test_cumulative_and_drawdowns(returns):
    R = pd.DataFrame({"VT": returns["VT"]})
    cum = cumulative(R, pd.Timestamp("2008-06-30"))
    assert cum.iloc[0, 0] == 1.0                           # all series start at 1
    assert abs(cum.iloc[-1, 0] - (1 + returns["VT"]).prod()) < 1e-9
    dd = drawdowns(cum)
    assert (dd <= 1e-12).all().all() and dd.iloc[0, 0] == 0


def test_calendar_year_returns(returns):
    annual = calendar_year_returns(returns)
    assert abs(annual.loc[2010, "VT"] - ((1 + returns.loc["2010", "VT"]).prod() - 1)) < 1e-12


def test_monte_carlo_matches_notebook_loop():
    """The app's Monte Carlo must give exactly the same paths as notebook section 9."""
    mu, sigma, contribution, years, n_sim = 0.084, 0.135, 7_500, 40, 2_000
    np.random.seed(2270)
    expected = np.zeros((n_sim, years))
    for i in range(n_sim):
        wealth = 0.0
        r = np.random.normal(mu, sigma, years)
        for t in range(years):
            wealth = (wealth + contribution) * (1 + r[t])
            expected[i, t] = wealth
    assert np.allclose(simulate_retirement(mu, sigma, contribution, years, n_sim=n_sim), expected)


def test_deterministic_path_formula():
    # annuity due: contributions at the start of each year
    det = deterministic_path(0.07, 1_000, 10)
    expected = 1_000 * ((1.07 ** 10 - 1) / 0.07) * 1.07
    assert abs(det[-1] - expected) < 1e-6


def test_load_data_layout(offline_yfinance):
    """load_data turns daily yfinance prices into month-end prices and a monthly risk-free rate."""
    import portfolio as pf
    prices_m, rf_m = pf.load_data("2008-06-01", "2026-10-31")
    assert list(prices_m.columns) == ["VT", "AGG"]
    assert prices_m.index[0] == pd.Timestamp("2008-06-30")          # first month with both funds
    assert prices_m.index[-1] == pd.Timestamp("2026-10-31")
    assert np.isnan(rf_m.iloc[0])                                    # shifted: rate known at the start of the month
    assert rf_m.dropna().between(0, 0.01).all()                      # monthly rate, not a percentage


def test_savings_plan():
    from portfolio import savings_plan
    r = pd.Series([0.10, -0.10, 0.0], index=pd.date_range("2020-01-31", periods=3, freq="ME"))
    value, paid = savings_plan(r, 100)
    # month 1: 100 * 1.1 = 110; month 2: (110 + 100) * 0.9 = 189; month 3: 189 + 100 = 289
    assert np.allclose(value, [110, 189, 289])
    assert list(paid) == [100, 200, 300]


def test_end_weights(returns):
    from portfolio import end_weights
    out, weights = backtest(returns, {"VT": 0.8, "AGG": 0.2}, None, 0.0, False)
    w = end_weights(weights, returns.iloc[-1])
    assert abs(w.sum() - 1) < 1e-12
    # buy-and-hold: end weights = initial dollars grown with each asset's total return
    dollars = pd.Series({"VT": 0.8, "AGG": 0.2}) * (1 + returns).prod()
    assert np.allclose(w, dollars / dollars.sum())
