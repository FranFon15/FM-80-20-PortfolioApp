"""Tests that open the Streamlit app, change the settings and check that nothing breaks.
They use fake data (see conftest.py), so they do not depend on Yahoo Finance."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app(**settings):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    for key, value in settings.items():
        widget = at.slider(key=key) if key in ("equity", "tc") else at.radio(key=key)
        widget.set_value(value)
    if settings:
        at.run()
    return at


def test_app_runs_with_default_settings(offline_yfinance):
    at = run_app()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == "Global Growth 80/20 Portfolio"
    labels = [m.label for m in at.metric]
    for label in ("CAGR", "Volatility", "Sharpe ratio", "Maximum drawdown", "Median at retirement"):
        assert label in labels
    assert len(at.tabs) == 4


@pytest.mark.parametrize("settings", [
    {"equity": 100},
    {"equity": 0},
    {"equity": 60, "freq": "Monthly"},
    {"equity": 80, "freq": "Annual", "tc": 50},
    {"freq": "Never (buy-and-hold)", "tc": 0},
])
def test_app_runs_with_other_settings(offline_yfinance, settings):
    at = run_app(**settings)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_reset_button_restores_the_group_strategy(offline_yfinance):
    """Every widget (sidebar and simulation tab) must show the group's strategy again after a reset."""
    import datetime as dt
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    defaults = {"equity": 80, "freq": "Quarterly", "tc": 10, "contribution": 7_500, "start_age": 25,
                "retire_age": 65, "start": at.date_input(key="start").value, "end": at.date_input(key="end").value}

    # change everything
    at.slider(key="equity").set_value(40)
    at.radio(key="freq").set_value("Monthly")
    at.slider(key="tc").set_value(65)
    at.date_input(key="start").set_value(dt.date(2016, 6, 15))
    at.number_input(key="contribution").set_value(10_000)
    at.number_input(key="start_age").set_value(30)
    at.run()
    assert not at.exception, at.exception
    assert at.slider(key="equity").value == 40

    at.button[0].click().run()
    assert not at.exception, at.exception
    for key, widget in [("equity", at.slider), ("tc", at.slider), ("freq", at.radio),
                        ("start", at.date_input), ("end", at.date_input), ("contribution", at.number_input),
                        ("start_age", at.number_input), ("retire_age", at.number_input)]:
        assert widget(key=key).value == defaults[key], key
    # the text under the slider must agree with the slider
    assert any("80% VT · 20% AGG" in c.value for c in at.caption)


def snapshot(at):
    """Every number the user sees: metric cards, table, captions and the interpretation box."""
    return {
        "metrics": [(m.label, m.value, m.delta) for m in at.metric],
        "table": at.dataframe[0].value.to_dict(),
        "captions": [c.value for c in at.caption],
        "text": [m.value for m in at.markdown],
    }


def test_reset_brings_back_every_number(offline_yfinance):
    """After changing everything and pressing reset, the app must show exactly what it showed at the start."""
    import datetime as dt
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    before = snapshot(at)

    at.slider(key="equity").set_value(30)
    at.radio(key="freq").set_value("Never (buy-and-hold)")
    at.slider(key="tc").set_value(90)
    at.date_input(key="start").set_value(dt.date(2012, 1, 31))
    at.date_input(key="end").set_value(dt.date(2020, 12, 31))
    at.number_input(key="contribution").set_value(20_000)
    at.number_input(key="start_age").set_value(40)
    at.number_input(key="retire_age").set_value(70)
    at.run()
    assert not at.exception, at.exception
    assert snapshot(at) != before                     # the changes really changed the numbers

    at.button[0].click().run()
    assert not at.exception, at.exception
    after = snapshot(at)
    for part in before:
        assert after[part] == before[part], part
