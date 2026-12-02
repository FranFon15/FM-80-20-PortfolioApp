"""Streamlit app: Global Growth 80/20 Portfolio (VT/AGG).
Run locally with:  streamlit run app.py
"""
import datetime as dt

import pandas as pd
import streamlit as st

from portfolio import BONDS, PERIODS_PER_YEAR, STOCKS, backtest, load_data, performance

# Same explicit sample as the group notebook
DATA_START = "2008-06-01"      # VT started trading in late June 2008
DATA_END = "2026-10-31"        # last full month in the notebook

st.set_page_config(page_title="Global Growth 80/20 Portfolio", layout="wide")
st.title("Global Growth 80/20 Portfolio")
st.write(
    "Backtest of a portfolio of **VT** (Vanguard Total World Stock ETF) and **AGG** "
    "(iShares Core US Aggregate Bond ETF), compared with **100% VT** and a **60/40 VT/AGG** "
    "portfolio. Change the assumptions on the left to see how the results change. "
    "Monthly data from Yahoo Finance, prices adjusted for dividends and splits, in USD."
)


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from Yahoo Finance...")
def get_data():
    return load_data(DATA_START, DATA_END)


prices_m, rf_m = get_data()

# ---------------- User assumptions ----------------
st.sidebar.header("Assumptions")
equity_pct = st.sidebar.slider("Equity weight (VT), %", 0, 100, 80, step=5,
                               help="The rest is invested in bonds (AGG).")
freq_label = st.sidebar.selectbox("Rebalancing frequency",
                                  ["Quarterly", "Monthly", "Annual", "Never (buy-and-hold)"])
FREQ = {"Monthly": "M", "Quarterly": "Q", "Annual": "A", "Never (buy-and-hold)": None}[freq_label]
tc_bps = st.sidebar.number_input("Transaction costs (basis points per unit traded)",
                                 min_value=0, max_value=200, value=10, step=5)

first_month = prices_m.index[0].date()
last_month = prices_m.index[-1].date()
start_date = st.sidebar.date_input("Start (value of $1 at this month-end)", first_month,
                                   min_value=first_month, max_value=last_month)
end_date = st.sidebar.date_input("End", last_month, min_value=first_month, max_value=last_month)

# ---------------- Sample selected by the user ----------------
prices = prices_m.loc[pd.Timestamp(start_date) + pd.offsets.MonthEnd(0):
                      pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)]
returns = prices.pct_change().dropna()
if len(returns) < 24:
    st.error("Please choose a sample of at least 24 months.")
    st.stop()
rf = rf_m.reindex(returns.index).ffill().fillna(0.0)

# ---------------- Backtests ----------------
w_eq = equity_pct / 100
strategy_name = f"{equity_pct}/{100 - equity_pct} {freq_label.lower()}"
strategy = backtest(returns, {STOCKS: w_eq, BONDS: 1 - w_eq}, FREQ, tc_bps, initial_cost=True)

R = pd.DataFrame({strategy_name: strategy["net"]})
# benchmarks: quarterly rebalanced, no transaction costs (as in the notebook)
R["100% VT"] = backtest(returns, {STOCKS: 1.0}, "Q", 0.0, False)["net"]
R["60/40 VT/AGG"] = backtest(returns, {STOCKS: 0.6, BONDS: 0.4}, "Q", 0.0, False)["net"]

# ---------------- Cumulative performance ----------------
cum = (1 + R).cumprod()
cum = pd.concat([pd.DataFrame(1.0, index=[prices.index[0]], columns=R.columns), cum])
st.subheader("Cumulative performance (value of $1, all series start at 1)")
st.line_chart(cum)

# ---------------- Performance measures ----------------
perf = pd.DataFrame({c: performance(R[c], R["100% VT"], rf) for c in R})
pct_rows = ["Annualized average return", "CAGR", "Annualized volatility",
            "Annualized alpha", "Annualized tracking error", "Maximum drawdown"]
shown = perf.copy().astype(object)
for row in perf.index:
    for col in perf.columns:
        v = perf.loc[row, col]
        if pd.isna(v):
            shown.loc[row, col] = "–"
        elif row in pct_rows:
            shown.loc[row, col] = f"{v:.2%}"
        else:
            shown.loc[row, col] = f"{v:.2f}"

st.subheader("Performance measures")
st.dataframe(shown, use_container_width=True)
st.caption(
    f"Sample {returns.index[0]:%b %Y} to {returns.index[-1]:%b %Y} ({len(returns)} months). "
    "Alpha, beta, tracking error and information ratio against 100% VT. "
    "Means × 12, volatilities × √12; beta is not annualized. "
    "Risk-free rate: 13-week T-bill (^IRX). "
    f"The strategy pays {tc_bps} bps per unit traded; benchmarks carry no costs."
)

c1, c2 = st.columns(2)
c1.metric("Average annual turnover", f"{strategy['turnover'].mean() * PERIODS_PER_YEAR:.1%}")
c2.metric("Total transaction costs", f"{strategy['cost'].sum():.2%}")

st.divider()
st.caption("2270 Financial Modeling, Nova SBE, Group AD. Past performance does not predict future returns. "
           "The calculations follow the group's Jupyter notebook.")
