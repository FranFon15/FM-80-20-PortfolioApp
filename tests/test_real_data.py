"""Checks the app's calculations on the real Yahoo Finance data against the numbers in the prospectus
(Table 1: 80/20 quarterly, 10 bps, Jul 2008 - Oct 2026). Skipped if Yahoo Finance cannot be reached."""
import numpy as np
import pandas as pd
import pytest

import portfolio as pf


@pytest.fixture(scope="module")
def real_data():
    try:
        prices_m, rf_m = pf.load_data("2008-06-01", "2026-10-31")
    except Exception as e:                       # no internet or Yahoo Finance down
        pytest.skip(f"Yahoo Finance not reachable: {e}")
    if prices_m.empty:
        pytest.skip("Yahoo Finance returned no data")
    return prices_m, rf_m


def test_matches_prospectus_table_1(real_data):
    prices_m, rf_m = real_data
    returns = prices_m.pct_change().dropna()
    rf = rf_m.reindex(returns.index).ffill()
    strat, _ = pf.backtest(returns, {"VT": 0.8, "AGG": 0.2}, "Q", 10.0, initial_cost=True)
    vt, _ = pf.backtest(returns, {"VT": 1.0}, "Q", 0.0, False)
    perf = pf.performance(strat["net"], vt["net"], rf)

    assert len(returns) == 220
    # Yahoo Finance can revise adjusted prices slightly, so we allow small differences
    assert perf["CAGR"] == pytest.approx(0.0776, abs=0.001)
    assert perf["Annualized volatility"] == pytest.approx(0.1354, abs=0.001)
    assert perf["Sharpe ratio"] == pytest.approx(0.52, abs=0.01)
    assert perf["Beta"] == pytest.approx(0.82, abs=0.01)
    assert perf["Maximum drawdown"] == pytest.approx(-0.377, abs=0.005)
