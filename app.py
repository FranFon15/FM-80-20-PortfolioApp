"""Streamlit app: Global Growth Portfolio (VT/AGG), the group's 80/20 retirement strategy.
Run locally with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import portfolio

# Streamlit Cloud can keep an old copy of portfolio.py in memory after an update;
# reloading it makes sure the app always uses the version in the repository.
importlib.reload(portfolio)
from portfolio import (BONDS, PERIODS_PER_YEAR, STOCKS, backtest, calendar_year_returns, cumulative,
                       deterministic_path, drawdowns, end_weights, load_data, performance, savings_plan,
                       simulate_retirement)

# Same explicit sample as the group notebook
DATA_START = "2008-06-01"      # VT started trading in late June 2008
DATA_END = "2026-10-31"        # last full month in the notebook

MAIN_BENCH, SECOND_BENCH = "100% VT", "60/40 VT/AGG"
BLUE, GREY, ORANGE, GREEN, RED = "#1f4e79", "#9aa5b1", "#e08a2c", "#2e8b57", "#c0392b"

st.set_page_config(page_title="Global Growth Portfolio", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      div[data-testid="stMetric"] {background: #f4f7fb; border: 1px solid #e1e8f0;
                                   border-radius: 10px; padding: 12px 16px;}
      .insight {background: #eef4fa; border-left: 4px solid #1f4e79; border-radius: 6px;
                padding: 12px 16px; margin: 4px 0 12px 0;}
      .mix {font-size: 1.15rem; color: #1f4e79; font-weight: 600; margin-top: -0.6rem;}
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

# ======================= Settings and reset =======================
MONTHS = [d.date() for d in prices_m.index]           # month-ends the user can choose from
first_month, last_month = MONTHS[0], MONTHS[-1]

# The group's strategy. Every setting lives in st.session_state under its key, so the reset button
# can put all widgets back to these values.
DEFAULTS = {"equity": 80, "freq": "Quarterly", "tc": 10, "start": first_month, "end": last_month,
            "amount": 10_000, "show": "Growth of $1", "monthly": 625,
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


def set_last_years(n_years):
    """Quick period buttons: the last n years of the sample (or the full sample if None)."""
    start = first_month if n_years is None else MONTHS[max(0, len(MONTHS) - 1 - 12 * n_years)]
    st.session_state["start"] = start
    st.session_state["end"] = last_month


# ======================= Sidebar =======================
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
b1, b2, b3, b4 = st.sidebar.columns(4)
b1.button("All", on_click=set_last_years, args=(None,), use_container_width=True)
b2.button("15Y", on_click=set_last_years, args=(15,), use_container_width=True)
b3.button("10Y", on_click=set_last_years, args=(10,), use_container_width=True)
b4.button("5Y", on_click=set_last_years, args=(5,), use_container_width=True)
f1, f2 = st.sidebar.columns(2)
start_date = f1.selectbox("From", MONTHS, key="start", format_func=lambda d: f"{d:%b %Y}",
                          help="$1 is invested at the end of this month; the first return is the next month's.")
end_date = f2.selectbox("To", MONTHS, key="end", format_func=lambda d: f"{d:%b %Y}")

st.sidebar.markdown("**Your money**")
amount = st.sidebar.number_input("Initial investment ($)", 100, 10_000_000, step=1_000, key="amount",
                                 help="Used for the dollar amounts in the text and in the 'My investment' chart.")
st.sidebar.button("↺ Reset to the group's strategy", use_container_width=True, on_click=reset_to_group_strategy)

# ======================= Sample and backtests =======================
prices = prices_m.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]
returns = prices.pct_change().dropna()
if len(returns) < 24:
    st.error("Please choose a sample of at least 24 months.")
    st.stop()
rf = rf_m.reindex(returns.index).ffill().fillna(0.0)

w_eq = equity_pct / 100
FREQ_NAME = {"Monthly": "monthly", "Quarterly": "quarterly", "Annual": "annual",
             "Never (buy-and-hold)": "buy-and-hold"}
STRAT = f"{equity_pct}/{100 - equity_pct} {FREQ_NAME[freq_label]}"
strat_weights = {STOCKS: w_eq, BONDS: 1 - w_eq}
strategy, strat_w = backtest(returns, strat_weights, FREQ, tc_bps, initial_cost=True)

R = pd.DataFrame({STRAT: strategy["net"]})
# benchmarks: quarterly rebalanced, no transaction costs (as in the notebook)
R[MAIN_BENCH] = backtest(returns, {STOCKS: 1.0}, "Q", 0.0, False)[0]["net"]
R[SECOND_BENCH] = backtest(returns, {STOCKS: 0.6, BONDS: 0.4}, "Q", 0.0, False)[0]["net"]
colour = {STRAT: BLUE, MAIN_BENCH: GREY, SECOND_BENCH: ORANGE}

perf = pd.DataFrame({c: performance(R[c], R[MAIN_BENCH], rf) for c in R})
perf_2nd = performance(R[STRAT], R[SECOND_BENCH], rf)
cum = cumulative(R, prices.index[0])
dd = drawdowns(cum)
period = f"{returns.index[0]:%b %Y} – {returns.index[-1]:%b %Y}"
n_years = len(returns) / PERIODS_PER_YEAR
p, b = perf[STRAT], perf[MAIN_BENCH]


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x:.{d}%}"


def money(x):
    return f"${x:,.0f}"


def money_delta(x):
    """Signed amount with the sign first ('-$6,638'), so Streamlit colours the change correctly."""
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def style(fig, height, yformat=None, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.1, x=0), plot_bgcolor="white", **layout)
    fig.update_yaxes(gridcolor="#eceff3", tickformat=yformat)
    fig.update_xaxes(gridcolor="#eceff3")
    return fig


def line_chart(df, yaxis_title, yformat=None, height=420):
    fig = go.Figure()
    for c in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=c, mode="lines",
                                 line=dict(color=colour.get(c), width=3 if c == STRAT else 1.8)))
    return style(fig, height, yformat, yaxis_title=yaxis_title)


def key(name):
    return f"{name}_{st.session_state.view}"


REBAL_PHRASE = {"Monthly": "rebalanced monthly", "Quarterly": "rebalanced quarterly",
                "Annual": "rebalanced annually", "Never (buy-and-hold)": "never rebalanced (buy-and-hold)"}
RULE_PHRASE = {"Monthly": "traded back to target at the end of every month",
               "Quarterly": "traded back to target at the end of every quarter",
               "Annual": "traded back to target at the end of every year",
               "Never (buy-and-hold)": "bought once and never traded back (buy-and-hold)"}

# ======================= Header =======================
st.title("Global Growth Portfolio")
st.markdown(f"<div class='mix'>{equity_pct}% global stocks (VT) · {100 - equity_pct}% US bonds (AGG) · "
            f"{REBAL_PHRASE[freq_label]}</div>", unsafe_allow_html=True)
st.markdown(
    f"A long-term retirement portfolio for a **25-year-old US investor** with a 40-year horizon. "
    f"Change the assumptions on the left and compare the result with **{MAIN_BENCH}** and a **{SECOND_BENCH}** "
    f"portfolio. The group's strategy is 80/20, rebalanced quarterly.  \n"
    f"<span style='color:#6b7785'>Backtest {period} ({n_years:.1f} years) · monthly data in USD · "
    f"Yahoo Finance</span>",
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(f"{money(amount)} became", money(amount * cum[STRAT].iloc[-1]),
          f"{money_delta(amount * (cum[STRAT].iloc[-1] - cum[MAIN_BENCH].iloc[-1]))} vs 100% VT",
          help=f"Value at the end of the sample of {money(amount)} invested at the start, after costs.")
m2.metric("CAGR", pct(p["CAGR"]), f"{(p['CAGR'] - b['CAGR']) * 100:+.1f} pp vs 100% VT",
          help="Compound annual growth rate: the steady yearly return that turns the starting value into the "
               "end value. Lower than the average return because of ups and downs.")
m3.metric("Volatility", pct(p["Annualized volatility"]),
          f"{(p['Annualized volatility'] - b['Annualized volatility']) * 100:+.1f} pp vs 100% VT",
          delta_color="inverse",
          help="How much yearly returns swing around their average (standard deviation). Lower is calmer.")
m4.metric("Sharpe ratio", f"{p['Sharpe ratio']:.2f}", f"{p['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs 100% VT",
          help="Return above the T-bill rate per unit of risk. Higher means more reward for each unit of risk.")
m5.metric("Maximum drawdown", pct(p["Maximum drawdown"]),
          f"{(p['Maximum drawdown'] - b['Maximum drawdown']) * 100:+.1f} pp vs 100% VT",
          help="The worst fall from a previous peak: the biggest loss an investor would have lived through.")

st.markdown(
    f"<div class='insight'>With <b>{equity_pct}% in stocks</b>, {money(amount)} invested at the start would have "
    f"fallen to about <b>{money(amount * (1 + p['Maximum drawdown']))}</b> at the worst point, against "
    f"{money(amount * (1 + b['Maximum drawdown']))} for 100% VT, and grown to "
    f"<b>{money(amount * cum[STRAT].iloc[-1])}</b> by the end (100% VT: {money(amount * cum[MAIN_BENCH].iloc[-1])}). "
    f"Beta of <b>{p['Beta']:.2f}</b>: when global stocks moved 10% above the T-bill rate, this portfolio moved about "
    f"{10 * p['Beta']:.1f}% on average.</div>",
    unsafe_allow_html=True,
)

tab_strat, tab_perf, tab_risk, tab_plan, tab_mc, tab_about = st.tabs(
    ["🎯 Strategy", "📈 Performance", "🛡️ Risk", "💰 Savings plan", "🎲 Retirement simulation", "ℹ️ Method"])

# ======================= Strategy tab =======================
with tab_strat:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Who is this for?")
        st.markdown("""
- **Client:** a 25-year-old in the US, saving for retirement at 65, for example through an IRA.
- **Objective:** grow savings over 40 years, accepting large swings along the way.
- **Attitude to risk:** high capacity for risk (long horizon, decades of future salary), but a bond cushion makes
  the bad years easier to sit through, so the client keeps investing.
""")
        st.subheader("What does it hold, and why?")
        st.markdown(f"""
- **VT – Vanguard Total World Stock ETF:** about 10,000 companies in developed and emerging markets in a single,
  low-cost fund. The growth engine of the portfolio.
- **AGG – iShares Core US Aggregate Bond ETF:** US government, mortgage and investment-grade corporate bonds,
  in US dollars. The cushion when stock markets fall.
- **Rule:** {equity_pct}/{100 - equity_pct} weights, {RULE_PHRASE[freq_label]}. No forecasting,
  only information available at the time.
""")
    with right:
        st.subheader("Allocation")
        drift = end_weights(strat_w, returns.iloc[-1]).reindex([STOCKS, BONDS]).fillna(0.0)
        target = pd.Series(strat_weights).reindex([STOCKS, BONDS])
        fig = go.Figure()
        for i, (name, w) in enumerate([("Target", target), (f"At {returns.index[-1]:%b %Y}", drift)]):
            fig.add_trace(go.Pie(labels=[f"{STOCKS} (stocks)", f"{BONDS} (bonds)"], values=w.values, hole=0.6,
                                 sort=False, marker=dict(colors=[BLUE, ORANGE]), textinfo="percent",
                                 title=dict(text=name, font=dict(size=13)), domain=dict(column=i),
                                 hovertemplate="%{label}: %{percent}<extra></extra>"))
        fig.update_layout(grid=dict(rows=1, columns=2), height=280, margin=dict(l=0, r=0, t=10, b=10),
                          legend=dict(orientation="h", y=-0.05, x=0.15))
        st.plotly_chart(fig, use_container_width=True, key=key("chart_allocation"))
        if FREQ is None:
            st.caption("Buy-and-hold: the weights drift with prices and are never traded back.")
        else:
            st.caption(f"Right: weights at the end of the sample, after drifting since the last rebalancing "
                       f"({FREQ_NAME[freq_label]}).")

# ======================= Performance tab =======================
with tab_perf:
    st.subheader("Cumulative performance")
    show = st.radio("Show", ["Growth of $1", "My investment"], key="show", horizontal=True,
                    label_visibility="collapsed")
    if show == "Growth of $1":
        st.caption("Value of $1 invested at the start; all series start at 1. Hover to read the values.")
        st.plotly_chart(line_chart(cum, "Value of $1", yformat="$.2f"), use_container_width=True,
                        key=key("chart_cumulative"))
    else:
        st.caption(f"Value of your {money(amount)} invested at the start (the same curves as 'Growth of $1', "
                   f"multiplied by {money(amount)}).")
        st.plotly_chart(line_chart(cum * amount, "Value of the investment", yformat="$,.0f"),
                        use_container_width=True, key=key("chart_cumulative"))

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
        use_container_width=True, key=key("table_performance"),
    )
    st.caption(f"Alpha, beta, tracking error and information ratio against {MAIN_BENCH}. "
               "Means × 12, volatilities × √12; beta is not annualized. Risk-free rate: 13-week T-bill (^IRX). "
               f"The strategy pays {tc_bps} bps per unit traded; benchmarks carry no costs.")

    with st.expander("❓ What do these numbers mean for the client?"):
        st.markdown(f"""
- **Average return {pct(p['Annualized average return'])} and CAGR {pct(p['CAGR'])}:** the average month × 12 was
  {pct(p['Annualized average return'])}; money actually compounded at {pct(p['CAGR'])} a year. The gap is the cost
  of the ups and downs.
- **Volatility {pct(p['Annualized volatility'])}:** if yearly returns are roughly normal, about two years in three
  land within ±{p['Annualized volatility'] * 100:.1f} percentage points of the average; the rest are further away.
- **Sharpe ratio {p['Sharpe ratio']:.2f}** (100% VT: {b['Sharpe ratio']:.2f}): return above the T-bill rate per unit
  of risk. A similar Sharpe with lower volatility means the bonds removed risk without making each unit of risk
  less rewarding.
- **Beta {p['Beta']:.2f}:** when global stocks rose or fell 10% beyond the T-bill rate, the portfolio moved about
  {10 * p['Beta']:.1f}% on average. Beta is not annualized.
- **Alpha {pct(p['Annualized alpha'], 2)} a year:** return not explained by the stock-market exposure. A fixed-weight
  portfolio does not try to beat the market, so alpha close to zero is expected, not a failure.
- **Tracking error {pct(p['Annualized tracking error'], 2)} and information ratio {p['Information ratio']:.2f}:**
  how far, and how reliably, the portfolio's return differed from 100% VT. A negative information ratio means it
  earned less than 100% VT in exchange for lower risk; that is the purpose of the bonds.
- **Maximum drawdown {pct(p['Maximum drawdown'])}:** {money(amount)} would have fallen to about
  {money(amount * (1 + p['Maximum drawdown']))} at the worst point. The client must be able to live through this
  without selling.
""")

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Against {SECOND_BENCH}: beta", f"{perf_2nd['Beta']:.2f}")
    c2.metric(f"Against {SECOND_BENCH}: information ratio", f"{perf_2nd['Information ratio']:.2f}")
    c3.metric(f"Against {SECOND_BENCH}: alpha", pct(perf_2nd["Annualized alpha"], 2))

    st.subheader("Rebalancing and transaction costs")
    t1, t2 = st.columns(2)
    t1.metric("Average annual turnover", pct(strategy["turnover"].mean() * PERIODS_PER_YEAR),
              help="Share of the portfolio bought or sold in a typical year.")
    t2.metric("Total transaction costs over the sample", pct(strategy["cost"].sum(), 2))

    @st.cache_data(show_spinner=False)
    def sensitivity(returns, rf, rb, w_eq):
        out = {}
        for label, f in [("Monthly", "M"), ("Quarterly", "Q"), ("Annual", "A"), ("Never (buy-and-hold)", None)]:
            row = {}
            for bps in (0, 10, 25, 50):
                s, _ = backtest(returns, {STOCKS: w_eq, BONDS: 1 - w_eq}, f, bps, True)
                pr = performance(s["net"], rb, rf)
                row[f"Avg. return, {bps} bps"] = pr["Annualized average return"]
                if bps == 10:
                    row["Sharpe, 10 bps"] = pr["Sharpe ratio"]
                    row["Annual turnover"] = s["turnover"].mean() * PERIODS_PER_YEAR
            out[label] = row
        return pd.DataFrame(out).T

    sens = sensitivity(returns, rf, R[MAIN_BENCH], w_eq)
    sens_shown = sens.copy().astype(object)
    for c in sens.columns:
        sens_shown[c] = sens[c].map(lambda v, c=c: f"{v:.2f}" if c.startswith("Sharpe") else f"{v:.2%}")
    st.dataframe(sens_shown.style.apply(
        lambda r: ["background-color: #eef4fa; font-weight: bold" if r.name == freq_label else "" for _ in r],
        axis=1), use_container_width=True, key=key("table_sensitivity"))
    st.caption(f"{equity_pct}/{100 - equity_pct} portfolio over {period}; the highlighted row is the rebalancing "
               "rule chosen on the left. As in the prospectus (Table 3), costs barely change the result at "
               "realistic levels.")

# ======================= Risk tab =======================
with tab_risk:
    st.subheader("Drawdowns")
    st.caption("How far each portfolio was below its previous peak.")
    st.plotly_chart(line_chart(dd, "Drawdown", yformat=".0%", height=360), use_container_width=True,
                    key=key("chart_drawdown"))

    st.subheader("Calendar-year returns")
    annual = calendar_year_returns(R)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=annual.index.astype(str), y=annual[STRAT], name=f"{STRAT} (green gain, red loss)",
                         marker_color=[GREEN if v >= 0 else RED for v in annual[STRAT]]))
    for c in (MAIN_BENCH, SECOND_BENCH):
        fig.add_trace(go.Bar(x=annual.index.astype(str), y=annual[c], name=c, marker_color=colour[c], opacity=0.7))
    st.plotly_chart(style(fig, 380, ".0%", barmode="group"), use_container_width=True, key=key("chart_calendar"))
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
    for asset, c in [(STOCKS, BLUE), (BONDS, ORANGE)]:
        if asset in strat_w:
            fig.add_trace(go.Scatter(x=strat_w.index, y=strat_w[asset], name=asset, stackgroup="w",
                                     mode="none", fillcolor=c))
    st.plotly_chart(style(fig, 320, ".0%", yaxis_range=[0, 1]), use_container_width=True, key=key("chart_weights"))

# ======================= Savings plan tab =======================
with tab_plan:
    st.subheader("A monthly savings plan, on real history")
    monthly = st.columns([1, 2])[0].number_input("Invested every month ($)", 25, 10_000, step=25, key="monthly",
                              help="$625 a month is about $7,500 a year, the 2026 IRA contribution limit.")
    st.caption(f"If the client had invested {money(monthly)} at the start of every month from "
               f"{returns.index[0]:%b %Y} to {returns.index[-1]:%b %Y}, using the backtested monthly returns. "
               "New money is invested at the portfolio's current weights; it pays no extra transaction costs.")
    plan = {}
    for c in R.columns:
        plan[c], paid = savings_plan(R[c], monthly)
    plan = pd.DataFrame(plan)
    s1, s2, s3 = st.columns(3)
    s1.metric("Total paid in", money(paid.iloc[-1]))
    s2.metric(f"Value today ({STRAT})", money(plan[STRAT].iloc[-1]),
              f"{plan[STRAT].iloc[-1] / paid.iloc[-1] - 1:+.0%} on the money paid in")
    s3.metric("Value today (100% VT)", money(plan[MAIN_BENCH].iloc[-1]),
              f"{plan[MAIN_BENCH].iloc[-1] / paid.iloc[-1] - 1:+.0%} on the money paid in")
    fig = line_chart(plan, "Value of the savings plan", yformat="$,.0f")
    fig.add_trace(go.Scatter(x=paid.index, y=paid, name="Total paid in",
                             line=dict(color="black", dash="dot", width=1.5)))
    st.plotly_chart(fig, use_container_width=True, key=key("chart_plan"))
    low = (plan[STRAT] / paid - 1).idxmin()
    st.caption(f"Worst moment for the plan: {low:%b %Y}, when the {STRAT} plan was worth "
               f"{money(plan.loc[low, STRAT])} for {money(paid.loc[low])} paid in. Regular saving buys more "
               "when prices are low, which helps the plan recover.")

# ======================= Monte Carlo tab =======================
with tab_mc:
    st.subheader("Saving for retirement: 10,000 simulated lives")
    st.caption(f"As in the group notebook: yearly returns drawn from a normal distribution with the average return "
               f"and volatility of the backtest you selected ({period}; monthly × 12 and × √12). The monthly savings "
               "are simplified to one payment at the start of each year, as in the course's retirement model.")
    a1, a2, a3 = st.columns(3)
    contribution = a1.number_input("Yearly contribution ($)", 500, 50_000, step=500, key="contribution",
                                   help="$7,500 a year ≈ $625 a month.")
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
              help="Half of the simulated lives end above this, half below.")
    k2.metric("Bad case (5th percentile)", f"${np.percentile(final, 5) / 1e6:,.2f}M",
              help="Only 1 in 20 simulated lives ends below this.")
    k3.metric("Good case (95th percentile)", f"${np.percentile(final, 95) / 1e6:,.2f}M",
              help="Only 1 in 20 simulated lives ends above this.")
    k4.metric("Total contributed", f"${contribution * years / 1e6:,.2f}M")
    st.caption(f"In today's dollars (2.5% inflation a year over {years} years): median "
               f"${np.median(final) / deflator / 1e6:,.2f}M, bad case ${np.percentile(final, 5) / deflator / 1e6:,.2f}M, "
               f"good case ${np.percentile(final, 95) / deflator / 1e6:,.2f}M.")

    fig = go.Figure()
    p5, p25, p50, p75, p95 = (np.percentile(paths, q, axis=0) / 1e6 for q in (5, 25, 50, 75, 95))
    fig.add_trace(go.Scatter(x=ages, y=p95, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ages, y=p5, fill="tonexty", fillcolor="rgba(31,78,121,0.12)", line=dict(width=0),
                             name=f"{STRAT}: 5th–95th percentile"))
    fig.add_trace(go.Scatter(x=ages, y=p75, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ages, y=p25, fill="tonexty", fillcolor="rgba(31,78,121,0.25)", line=dict(width=0),
                             name=f"{STRAT}: 25th–75th percentile"))
    fig.add_trace(go.Scatter(x=ages, y=p50, name=f"{STRAT}: median", line=dict(color=BLUE, width=3)))
    for c in (MAIN_BENCH, SECOND_BENCH):
        fig.add_trace(go.Scatter(x=ages, y=np.percentile(mc[c][0], 50, axis=0) / 1e6, name=f"{c}: median",
                                 line=dict(color=colour[c], width=2)))
    fig.add_trace(go.Scatter(x=ages, y=det / 1e6, name=f"{STRAT}: {mu_s:.1%} every year",
                             line=dict(color="black", dash="dash", width=1.5)))
    fig.add_trace(go.Scatter(x=ages, y=contribution * np.arange(1, years + 1) / 1e6, name="Total contributions",
                             line=dict(color=GREY, width=1)))
    style(fig, 460, xaxis_title="Age", yaxis_title="Portfolio value (millions of USD, nominal)")
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
    fig.update_yaxes(tickprefix="$", ticksuffix="M")
    st.plotly_chart(fig, use_container_width=True, key=key("chart_mc"))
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
- **Savings plan:** a fixed amount at the start of every month, then the month's backtested return.
- **Retirement simulation:** yearly returns ~ N(μ, σ) from the selected backtest, 10,000 paths, seed 2270,
  contributions at the start of each year; today's dollars assume 2.5% inflation.
- **Limits:** one 18-year history with a severe crash and a long US bull market; no taxes or advisory fees;
  trades at month-end prices. Past performance does not predict future returns.

With the default settings, the numbers are the same as in the group's Jupyter notebook and Table 1 of the prospectus.
""")
    st.caption("2270 Financial Modeling · Nova School of Business and Economics · Group AD")
