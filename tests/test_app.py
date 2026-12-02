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
    at = run_app(equity=50, freq="Monthly")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.slider(key="equity").value == 80
    assert at.radio(key="freq").value == "Quarterly"
