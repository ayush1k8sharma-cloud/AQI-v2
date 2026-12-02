"""Run every page of the real app headlessly, with different filters."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["overview", "trends", "explore", "pollutants", "punjab", "forecast", "methodology", "about"]
FILTERS = [
    {},                                                           # defaults
    {"years": (2009, 2024)},                                      # full range incl. limited years
    {"years": (2009, 2012)},                                      # tiny data
    {"state": "Punjab", "season": "Post-monsoon"},
    {"state": "Mizoram", "years": (2024, 2024), "season": "Monsoon"},  # very small slice
]

pytestmark = pytest.mark.skipif(not (ROOT / "data/aqi_daily.parquet").exists(), reason="dataset not built")


def run(page, state=None):
    at = AppTest.from_file(str(ROOT / "app/views" / f"{page}.py"), default_timeout=180)
    for k, v in (state or {}).items():
        at.session_state[f"_{k}"] = v
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("filters", FILTERS, ids=lambda f: "-".join(f"{k}={v}" for k, v in f.items()) or "default")
def test_page_runs_without_errors(page, filters):
    at = run(page, filters)
    assert not at.exception, [e.value for e in at.exception]


def test_entry_point_and_navigation():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    for p in PAGES:
        at.switch_page(f"app/views/{p}.py").run()
        assert not at.exception, (p, [e.value for e in at.exception])


def test_forecast_try_it_changes_with_input():
    at = run("forecast")
    first = at.metric[0].value
    at.number_input[0].set_value(400)
    at.button[0].click().run()
    assert not at.exception
    assert at.metric[0].value != first
    assert int(at.metric[0].value) > int(first)


def test_explore_drilldown_other_station():
    at = run("explore")
    at.selectbox(key="ex_state").set_value("Delhi").run()
    assert not at.exception
    assert at.metric[0].value not in ("—", "")


def test_try_it_uses_real_readings_and_matches_saved_test_forecast():
    import datetime as dt
    import pandas as pd
    preds = pd.read_parquet(ROOT / "models/forecast_test_predictions.parquet")
    at = run("forecast")
    at.selectbox(key="fc_station").set_value("PB03").run()
    at.date_input(key="fc_date").set_value(dt.date(2024, 11, 3)).run()
    assert not at.exception
    real = pd.read_parquet(ROOT / "data/aqi_daily.parquet")
    pb = real[real["station_code"] == "PB03"].set_index("date")["aqi"]
    assert at.number_input[0].value == round(pb[pd.Timestamp("2024-11-03")])   # today's real AQI
    saved = preds[(preds["station_code"] == "PB03") & (preds["date"] == pd.Timestamp("2024-11-04"))]
    assert int(at.metric[0].value) == round(float(saved["forecast"].iloc[0]))
    assert any("Actual AQI on 04 Nov" in m.value for m in at.markdown)
