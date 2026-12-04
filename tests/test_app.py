"""Tests that open the Streamlit app, change the settings and check that nothing breaks.
They use fake data (see conftest.py), so they do not depend on Yahoo Finance."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TABS = ["Strategy", "Performance", "Risk", "Savings plan", "Retirement simulation", "Method"]


def open_app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def button(at, label):
    """The button whose label is exactly `label` (or ends with it, for '↺ Reset ...')."""
    return next(b for b in at.button if b.label == label or b.label.endswith(label) and label == "Reset to the group's strategy")


def assert_ok(at):
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_app_runs_with_default_settings(offline_yfinance):
    at = open_app()
    assert_ok(at)
    assert at.title[0].value == "Global Growth Portfolio"
    labels = [m.label for m in at.metric]
    for label in ("CAGR", "Volatility", "Sharpe ratio", "Maximum drawdown", "Median at retirement",
                  "Total paid in", "Average annual turnover"):
        assert label in labels, label
    assert "$10,000 became" in labels                      # initial investment used in the header
    assert len(at.tabs) == len(TABS)
    for name, tab in zip(TABS, at.tabs):
        assert name in tab.label
    assert len(at.dataframe) == 2                          # performance table + rebalancing/costs table
    assert any("80% global stocks" in m.value for m in at.markdown)


@pytest.mark.parametrize("settings", [
    {"equity": 100},
    {"equity": 0},
    {"equity": 60, "freq": "Monthly"},
    {"equity": 80, "freq": "Annual", "tc": 50},
    {"freq": "Never (buy-and-hold)", "tc": 0},
    {"show": "My investment", "amount": 250_000},
    {"monthly": 1_000, "contribution": 12_000, "start_age": 35, "retire_age": 67},
])
def test_app_runs_with_other_settings(offline_yfinance, settings):
    at = open_app()
    for k, v in settings.items():
        if k in ("equity", "tc"):
            at.slider(key=k).set_value(v)
        elif k in ("freq", "show"):
            at.radio(key=k).set_value(v)
        else:
            at.number_input(key=k).set_value(v)
    at.run()
    assert_ok(at)


@pytest.mark.parametrize("label, months", [("All", None), ("15Y", 180), ("10Y", 120), ("5Y", 60)])
def test_period_buttons(offline_yfinance, label, months):
    at = open_app()
    first, last = at.selectbox(key="start").value, at.selectbox(key="end").value
    button(at, label).click().run()
    assert_ok(at)
    start, end = at.selectbox(key="start").value, at.selectbox(key="end").value
    assert end == last
    if months is None:
        assert start == first
    else:
        assert (end.year - start.year) * 12 + end.month - start.month == months


def test_too_short_period_shows_a_message(offline_yfinance):
    at = open_app()
    at.selectbox(key="end").set_value(at.selectbox(key="start").value.replace(year=2009))
    at.run()
    assert any("at least 24 months" in e.value for e in at.error)


def test_reset_button_restores_the_group_strategy(offline_yfinance):
    """Every widget must show the group's strategy again after a reset."""
    at = open_app()
    defaults = {"equity": 80, "freq": "Quarterly", "tc": 10, "amount": 10_000, "show": "Growth of $1",
                "monthly": 625, "contribution": 7_500, "start_age": 25, "retire_age": 65,
                "start": at.selectbox(key="start").value, "end": at.selectbox(key="end").value}

    at.slider(key="equity").set_value(40)
    at.radio(key="freq").set_value("Monthly")
    at.slider(key="tc").set_value(65)
    at.number_input(key="amount").set_value(50_000)
    at.radio(key="show").set_value("My investment")
    at.number_input(key="monthly").set_value(900)
    at.number_input(key="contribution").set_value(10_000)
    at.number_input(key="start_age").set_value(30)
    at.run()
    button(at, "10Y").click().run()
    assert_ok(at)
    assert at.slider(key="equity").value == 40

    button(at, "Reset to the group's strategy").click().run()
    assert_ok(at)
    for k, widget in [("equity", at.slider), ("tc", at.slider), ("freq", at.radio), ("show", at.radio),
                      ("start", at.selectbox), ("end", at.selectbox), ("amount", at.number_input), ("monthly", at.number_input),
                      ("contribution", at.number_input), ("start_age", at.number_input),
                      ("retire_age", at.number_input)]:
        assert widget(key=k).value == defaults[k], k
    # the text under the slider must agree with the slider
    assert any("80% VT · 20% AGG" in c.value for c in at.caption)


def snapshot(at):
    """Every number the user sees: metric cards, tables, captions and texts."""
    return {
        "metrics": [(m.label, m.value, m.delta) for m in at.metric],
        "tables": [d.value.to_dict() for d in at.dataframe],
        "captions": [c.value for c in at.caption],
        "text": [m.value for m in at.markdown],
    }


def test_reset_brings_back_every_number(offline_yfinance):
    """After changing everything and pressing reset, the app must show exactly what it showed at the start."""
    at = open_app()
    before = snapshot(at)

    at.slider(key="equity").set_value(30)
    at.radio(key="freq").set_value("Never (buy-and-hold)")
    at.slider(key="tc").set_value(90)
    at.selectbox(key="start").set_value(at.selectbox(key="start").value.replace(year=2012))
    at.selectbox(key="end").set_value(at.selectbox(key="end").value.replace(year=2021))
    at.number_input(key="amount").set_value(1_000)
    at.number_input(key="monthly").set_value(100)
    at.number_input(key="contribution").set_value(20_000)
    at.number_input(key="start_age").set_value(40)
    at.number_input(key="retire_age").set_value(70)
    at.run()
    assert_ok(at)
    assert snapshot(at) != before                     # the changes really changed the numbers

    button(at, "Reset to the group's strategy").click().run()
    assert_ok(at)
    after = snapshot(at)
    for part in before:
        assert after[part] == before[part], part


def test_header_change_vs_benchmark_has_the_sign_first(offline_yfinance):
    """'-$6,638', not '$-6,638', so Streamlit shows a red down arrow for a shortfall."""
    at = open_app()
    delta = next(m.delta for m in at.metric if m.label.endswith("became"))
    assert delta[0] in "+-" and delta[1] == "$", delta


def test_strategy_text_follows_the_settings(offline_yfinance):
    """The mix line and the rule describe the chosen weights and rebalancing, not always 80/20 quarterly."""
    at = open_app()
    at.slider(key="equity").set_value(70)
    at.radio(key="freq").set_value("Never (buy-and-hold)")
    at.run()
    assert_ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert "70% global stocks" in text and "never rebalanced (buy-and-hold)" in text
    assert "70/30 weights, bought once and never traded back" in text
    assert "every quarter" not in text
