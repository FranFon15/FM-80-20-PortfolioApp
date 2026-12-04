"""Streamlit app: Global Growth 80/20 Portfolio (VT/AGG).
Run locally with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio import (BONDS, PERIODS_PER_YEAR, STOCKS, backtest, calendar_year_returns, cumulative,
                       deterministic_path, drawdowns, load_data, performance, simulate_retirement)

# Same explicit sample as the group notebook
DATA_START = "2008-06-01"      # VT started trading in late June 2008
DATA_END = "2026-10-31"        # last full month in the notebook

MAIN_BENCH, SECOND_BENCH = "100% VT", "60/40 VT/AGG"
COLOURS = {"strategy": "#1f4e79", MAIN_BENCH: "#9aa5b1", SECOND_BENCH: "#e08a2c"}

st.set_page_config(page_title="Global Growth 80/20 Portfolio", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      div[data-testid="stMetric"] {background: #f4f7fb; border: 1px solid #e1e8f0;
                                   border-radius: 10px; padding: 12px 16px;}
      .insight {background: #eef4fa; border-left: 4px solid #1f4e79; border-radius: 6px;
                padding: 12px 16px; margin: 4px 0 12px 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from Yahoo Finance...")
def get_data():
    return load_data(DATA_START, DATA_END)


try:
    prices_m, rf_m = get_data()
except Exception as e:                                  # network or Yahoo Finance problem
    st.error(f"Could not download data from Yahoo Finance. Please try again later. ({e})")
    st.stop()

# ======================= Sidebar: user assumptions =======================
first_month = prices_m.index[0].date()
last_month = prices_m.index[-1].date()

# The group's strategy. Every setting lives in st.session_state under its key, so the reset button
# can put all widgets (sidebar and simulation tab) back to these values.
DEFAULTS = {"equity": 80, "freq": "Quarterly", "tc": 10, "start": first_month, "end": last_month,
            "contribution": 7_500, "start_age": 25, "retire_age": 65}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
# "view" changes at every reset: charts and tables get new keys, so zoom, hidden legend items
# and table sorting also go back to the start
st.session_state.setdefault("view", 0)


def reset_to_group_strategy():
    """Runs before the widgets are drawn, so the widgets show the reset values."""
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["view"] += 1


st.sidebar.title("Assumptions")
equity_pct = st.sidebar.slider("Equity weight (VT)", 0, 100, step=5, format="%d%%", key="equity",
                               help="The rest is invested in US bonds (AGG). The group's strategy is 80%.")
st.sidebar.caption(f"Portfolio: **{equity_pct}% VT · {100 - equity_pct}% AGG**")
freq_label = st.sidebar.radio("Rebalancing", ["Monthly", "Quarterly", "Annual", "Never (buy-and-hold)"],
                              key="freq", help="How often the portfolio is traded back to the target weights.")
FREQ = {"Monthly": "M", "Quarterly": "Q", "Annual": "A", "Never (buy-and-hold)": None}[freq_label]
tc_bps = st.sidebar.slider("Transaction costs (bps per unit traded)", 0, 100, step=5, key="tc",
                           help="1 basis point = 0.01%. Charged on the initial purchase and at each rebalancing.")

st.sidebar.markdown("**Sample period**")
start_date = st.sidebar.date_input("Start ($1 invested at this month-end)",
                                   min_value=first_month, max_value=last_month, key="start")
end_date = st.sidebar.date_input("End", min_value=first_month, max_value=last_month, key="end")
st.sidebar.button("Reset to the group's strategy", use_container_width=True, on_click=reset_to_group_strategy)

# ======================= Sample and backtests =======================
prices = prices_m.loc[pd.Timestamp(start_date) + pd.offsets.MonthEnd(0):
                      pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)]
returns = prices.pct_change().dropna()
if len(returns) < 24:
    st.error("Please choose a sample of at least 24 months.")
    st.stop()
rf = rf_m.reindex(returns.index).ffill().fillna(0.0)

w_eq = equity_pct / 100
FREQ_NAME = {"Monthly": "monthly", "Quarterly": "quarterly", "Annual": "annual", "Never (buy-and-hold)": "buy-and-hold"}
STRAT = f"{equity_pct}/{100 - equity_pct} {FREQ_NAME[freq_label]}"
strategy, strat_w = backtest(returns, {STOCKS: w_eq, BONDS: 1 - w_eq}, FREQ, tc_bps, initial_cost=True)

R = pd.DataFrame({STRAT: strategy["net"]})
# benchmarks: quarterly rebalanced, no transaction costs (as in the notebook)
R[MAIN_BENCH] = backtest(returns, {STOCKS: 1.0}, "Q", 0.0, False)[0]["net"]
R[SECOND_BENCH] = backtest(returns, {STOCKS: 0.6, BONDS: 0.4}, "Q", 0.0, False)[0]["net"]
colour = {STRAT: COLOURS["strategy"], MAIN_BENCH: COLOURS[MAIN_BENCH], SECOND_BENCH: COLOURS[SECOND_BENCH]}

perf = pd.DataFrame({c: performance(R[c], R[MAIN_BENCH], rf) for c in R})
perf_2nd = performance(R[STRAT], R[SECOND_BENCH], rf)
cum = cumulative(R, prices.index[0])
dd = drawdowns(cum)
period = f"{returns.index[0]:%b %Y} – {returns.index[-1]:%b %Y}"


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x:.{d}%}"


def line_chart(df, yaxis_title, yformat=None, height=420):
    fig = go.Figure()
    for c in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=c, mode="lines",
                                 line=dict(color=colour.get(c), width=3 if c == STRAT else 1.8)))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0), yaxis_title=yaxis_title,
                      plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#eceff3", tickformat=yformat)
    fig.update_xaxes(gridcolor="#eceff3")
    return fig


# ======================= Header =======================
st.title("Global Growth 80/20 Portfolio")
st.markdown(
    f"A long-term retirement portfolio for a young US investor: **global stocks (VT)** for growth and "
    f"**US bonds (AGG)** as a cushion. Change the assumptions on the left and compare the result with "
    f"**{MAIN_BENCH}** and a **{SECOND_BENCH}** portfolio.  \n"
    f"<span style='color:#6b7785'>Backtest {period} · monthly data in USD · Yahoo Finance</span>",
    unsafe_allow_html=True,
)

p, b = perf[STRAT], perf[MAIN_BENCH]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Value of $1", f"${cum[STRAT].iloc[-1]:.2f}",
          f"{cum[STRAT].iloc[-1] - cum[MAIN_BENCH].iloc[-1]:+.2f} vs 100% VT")
m2.metric("CAGR", pct(p["CAGR"]), f"{(p['CAGR'] - b['CAGR']) * 100:+.1f} pp vs 100% VT")
m3.metric("Volatility", pct(p["Annualized volatility"]),
          f"{(p['Annualized volatility'] - b['Annualized volatility']) * 100:+.1f} pp vs 100% VT",
          delta_color="inverse")
m4.metric("Sharpe ratio", f"{p['Sharpe ratio']:.2f}", f"{p['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs 100% VT")
m5.metric("Maximum drawdown", pct(p["Maximum drawdown"]),
          f"{(p['Maximum drawdown'] - b['Maximum drawdown']) * 100:+.1f} pp vs 100% VT")

# A short interpretation that updates with the settings
worst = p["Maximum drawdown"]
st.markdown(
    f"<div class='insight'>With <b>{equity_pct}% in stocks</b>, $10,000 invested at the start would have fallen to "
    f"about <b>${10_000 * (1 + worst):,.0f}</b> at the worst point, against ${10_000 * (1 + b['Maximum drawdown']):,.0f} "
    f"for 100% VT, and grown to <b>${10_000 * cum[STRAT].iloc[-1]:,.0f}</b> by the end "
    f"(100% VT: ${10_000 * cum[MAIN_BENCH].iloc[-1]:,.0f}). "
    f"Beta of <b>{p['Beta']:.2f}</b>: when global stocks moved 10% above the T-bill rate, this portfolio moved about "
    f"{10 * p['Beta']:.1f}% on average.</div>",
    unsafe_allow_html=True,
)

tab_perf, tab_risk, tab_mc, tab_about = st.tabs(["📈 Performance", "🛡️ Risk", "🎲 Retirement simulation",
                                                 "ℹ️ Method"])

# ======================= Performance tab =======================
with tab_perf:
    st.subheader("Cumulative performance")
    st.caption("Value of $1 invested at the start; all series start at 1. Hover to read the values.")
    st.plotly_chart(line_chart(cum, "Value of $1", yformat="$.2f"), use_container_width=True, key=f"chart_cumulative_{st.session_state.view}")

    st.subheader("Performance measures")
    rows = {
        "Annualized average return": ("pct", 2), "CAGR": ("pct", 2), "Annualized volatility": ("pct", 2),
        "Sharpe ratio": ("num", 2), "Annualized alpha": ("pct", 2), "Beta": ("num", 2),
        "Annualized tracking error": ("pct", 2), "Information ratio": ("num", 2), "Maximum drawdown": ("pct", 1),
    }
    table = pd.DataFrame(index=list(rows), columns=perf.columns, dtype=object)
    for row, (kind, d) in rows.items():
        for c in perf.columns:
            v = perf.loc[row, c]
            table.loc[row, c] = "–" if pd.isna(v) else (f"{v:.{d}%}" if kind == "pct" else f"{v:.{d}f}")
    st.dataframe(
        table.style.set_properties(subset=[STRAT], **{"background-color": "#eef4fa", "font-weight": "bold"}),
        use_container_width=True, key=f"table_performance_{st.session_state.view}",
    )
    st.caption(f"Alpha, beta, tracking error and information ratio against {MAIN_BENCH}. "
               "Means × 12, volatilities × √12; beta is not annualized. Risk-free rate: 13-week T-bill (^IRX). "
               f"The strategy pays {tc_bps} bps per unit traded; benchmarks carry no costs.")

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Against {SECOND_BENCH}: beta", f"{perf_2nd['Beta']:.2f}")
    c2.metric(f"Against {SECOND_BENCH}: information ratio", f"{perf_2nd['Information ratio']:.2f}")
    c3.metric(f"Against {SECOND_BENCH}: alpha", pct(perf_2nd["Annualized alpha"], 2))

    st.subheader("Trading")
    t1, t2 = st.columns(2)
    t1.metric("Average annual turnover", pct(strategy["turnover"].mean() * PERIODS_PER_YEAR))
    t2.metric("Total transaction costs over the sample", pct(strategy["cost"].sum(), 2))

# ======================= Risk tab =======================
with tab_risk:
    st.subheader("Drawdowns")
    st.caption("How far each portfolio was below its previous peak.")
    st.plotly_chart(line_chart(dd, "Drawdown", yformat=".0%", height=360), use_container_width=True, key=f"chart_drawdown_{st.session_state.view}")

    st.subheader("Calendar-year returns")
    annual = calendar_year_returns(R)
    fig = go.Figure()
    for c in annual.columns:
        fig.add_trace(go.Bar(x=annual.index.astype(str), y=annual[c], name=c, marker_color=colour[c]))
    fig.update_layout(barmode="group", height=380, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.1, x=0), plot_bgcolor="white", yaxis_tickformat=".0%")
    fig.update_yaxes(gridcolor="#eceff3")
    st.plotly_chart(fig, use_container_width=True, key=f"chart_calendar_{st.session_state.view}")
    first_full = returns.index[0].year if returns.index[0].month == 1 else returns.index[0].year + 1
    last_full = returns.index[-1].year if returns.index[-1].month == 12 else returns.index[-1].year - 1
    full_years = annual.loc[first_full:last_full, STRAT] if last_full >= first_full else annual[STRAT].iloc[:0]
    if len(full_years):
        st.caption(f"The strategy lost money in {(full_years < 0).sum()} of {len(full_years)} full calendar years "
                   f"({first_full}–{last_full}); worst full year: {full_years.idxmin()} ({full_years.min():.1%}). "
                   "First and last bars may be partial years.")

    st.subheader("Weights over time")
    st.caption("Weights drift with prices between rebalancing dates.")
    fig = go.Figure()
    for asset, c in [(STOCKS, COLOURS["strategy"]), (BONDS, COLOURS[SECOND_BENCH])]:
        if asset in strat_w:
            fig.add_trace(go.Scatter(x=strat_w.index, y=strat_w[asset], name=asset, stackgroup="w",
                                     mode="none", fillcolor=c))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis_tickformat=".0%",
                      yaxis_range=[0, 1], legend=dict(orientation="h", y=1.1, x=0), plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, key=f"chart_weights_{st.session_state.view}")

# ======================= Monte Carlo tab =======================
with tab_mc:
    st.subheader("Saving for retirement: 10,000 simulated lives")
    st.caption("As in the group notebook: yearly returns drawn from a normal distribution with the backtested "
               "average return and volatility (monthly × 12 and × √12), contributions at the start of each year.")
    a1, a2, a3 = st.columns(3)
    contribution = a1.number_input("Yearly contribution ($)", 500, 50_000, step=500, key="contribution")
    start_age = a2.number_input("Starting age", 18, 60, key="start_age")
    retire_age = a3.number_input("Retirement age", 23, 75, key="retire_age")
    if retire_age < start_age + 5:
        st.warning("The retirement age must be at least 5 years after the starting age.")
        st.stop()
    years = int(retire_age - start_age)
    inflation = 0.025

    @st.cache_data(show_spinner=False)
    def run_mc(mu, sigma, contribution, years):
        return simulate_retirement(mu, sigma, contribution, years)

    ages = np.arange(start_age + 1, retire_age + 1)
    mc = {}
    for c in R.columns:
        mu, sigma = R[c].mean() * PERIODS_PER_YEAR, R[c].std() * np.sqrt(PERIODS_PER_YEAR)
        mc[c] = (run_mc(mu, sigma, contribution, years), deterministic_path(mu, contribution, years), mu)
    paths, det, mu_s = mc[STRAT]
    final = paths[:, -1]

    k1, k2, k3, k4 = st.columns(4)
    deflator = (1 + inflation) ** years
    k1.metric("Median at retirement", f"${np.median(final) / 1e6:,.2f}M",
              f"${np.median(final) / deflator / 1e6:,.2f}M in today's dollars", delta_color="off")
    k2.metric("Bad case (5th percentile)", f"${np.percentile(final, 5) / 1e6:,.2f}M")
    k3.metric("Good case (95th percentile)", f"${np.percentile(final, 95) / 1e6:,.2f}M")
    k4.metric("Total contributed", f"${contribution * years / 1e6:,.2f}M")

    fig = go.Figure()
    p5, p25, p50, p75, p95 = (np.percentile(paths, q, axis=0) / 1e6 for q in (5, 25, 50, 75, 95))
    fig.add_trace(go.Scatter(x=ages, y=p95, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ages, y=p5, fill="tonexty", fillcolor="rgba(31,78,121,0.12)", line=dict(width=0),
                             name=f"{STRAT}: 5th–95th percentile"))
    fig.add_trace(go.Scatter(x=ages, y=p75, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ages, y=p25, fill="tonexty", fillcolor="rgba(31,78,121,0.25)", line=dict(width=0),
                             name=f"{STRAT}: 25th–75th percentile"))
    fig.add_trace(go.Scatter(x=ages, y=p50, name=f"{STRAT}: median", line=dict(color=COLOURS["strategy"], width=3)))
    for c in (MAIN_BENCH, SECOND_BENCH):
        fig.add_trace(go.Scatter(x=ages, y=np.percentile(mc[c][0], 50, axis=0) / 1e6, name=f"{c}: median",
                                 line=dict(color=colour[c], width=2)))
    fig.add_trace(go.Scatter(x=ages, y=det / 1e6, name=f"{STRAT}: {mu_s:.1%} every year",
                             line=dict(color="black", dash="dash", width=1.5)))
    fig.add_trace(go.Scatter(x=ages, y=contribution * np.arange(1, years + 1) / 1e6, name="Total contributions",
                             line=dict(color="#9aa5b1", width=1)))
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      xaxis_title="Age", yaxis_title="Portfolio value (millions of USD, nominal)",
                      legend=dict(orientation="h", y=1.12, x=0), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#eceff3", tickprefix="$", ticksuffix="M")
    st.plotly_chart(fig, use_container_width=True, key=f"chart_mc_{st.session_state.view}")
    st.caption(f"{np.mean(final < det[-1]):.0%} of simulated lives end below the fixed-{mu_s:.1%} path: a few very "
               "good paths pull the average up. The model assumes independent, normal yearly returns, so it "
               "understates crashes and runs of bad years. Illustrations, not forecasts.")

# ======================= Method tab =======================
with tab_about:
    st.subheader("How the numbers are calculated")
    st.markdown(f"""
- **Data:** Yahoo Finance (`yfinance`). Daily prices adjusted for dividends and splits, converted to month-end.
  Full sample in the code: {DATA_START} to {DATA_END}; VT started trading in late June 2008.
- **Returns:** simple monthly returns in USD, net of fund expense ratios.
- **Backtest:** starts with \\$1 and follows the dollars held in each fund. Weights drift with prices and are traded
  back to the target at each rebalancing date. Costs = basis points × dollars traded, also on the initial purchase.
  Benchmarks are rebalanced quarterly and carry no costs.
- **No look-ahead:** the weights are fixed and every trade uses only prices up to the rebalancing date.
- **Risk-free rate:** 13-week US Treasury bill yield (^IRX), previous month-end value ÷ 12.
- **Measures:** average return × 12; volatility × √12; Sharpe = mean excess return / std of excess return × √12;
  beta = Cov/Var of monthly excess returns (not annualized); alpha × 12; information ratio = mean active return /
  tracking error × √12; maximum drawdown from \\$1 at the start.
- **Limits:** one 18-year history with a severe crash and a long US bull market; no taxes or advisory fees;
  trades at month-end prices. Past performance does not predict future returns.

The calculations are the same as in the group's Jupyter notebook.
""")
    st.caption("2270 Financial Modeling · Nova School of Business and Economics · Group AD")
