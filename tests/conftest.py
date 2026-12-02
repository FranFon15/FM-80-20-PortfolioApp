"""Shared test helpers: fake market data, so the tests do not depend on Yahoo Finance."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # so `import portfolio` works from the tests folder


def fake_returns(n=220, seed=1):
    """Monthly returns that look roughly like VT (stocks) and AGG (bonds)."""
    idx = pd.date_range("2008-07-31", periods=n, freq="ME")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"VT": rng.normal(0.008, 0.045, n), "AGG": rng.normal(0.003, 0.012, n)}, index=idx)


def fake_download(tickers, start=None, end=None, **kwargs):
    """Replaces yfinance.download: daily prices with the same layout as yfinance (columns ('Close', ticker))."""
    days = pd.bdate_range("2008-06-02", "2026-10-30")
    rng = np.random.default_rng(7)
    if isinstance(tickers, str):
        tickers = [tickers]
    data = {}
    for t in tickers:
        if t == "^IRX":
            data[("Close", t)] = np.clip(1.5 + np.cumsum(rng.normal(0, 0.02, len(days))), 0.0, 6.0)
        else:
            vol = 0.011 if t == "VT" else 0.003
            prices = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol, len(days))))
            if t == "VT":
                prices[:16] = np.nan          # VT starts trading in late June 2008, as in reality
            data[("Close", t)] = prices
    df = pd.DataFrame(data, index=days)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


@pytest.fixture
def returns():
    return fake_returns()


@pytest.fixture
def offline_yfinance(monkeypatch):
    """Makes the app use fake data instead of downloading from Yahoo Finance."""
    import yfinance
    monkeypatch.setattr(yfinance, "download", fake_download)
