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


def test_overview_station_spotlight_and_calendar():
    at = run("overview")
    at.selectbox(key="ov_station").set_value("PB03").run()
    assert not at.exception
    labels = [x.label for x in at.metric]
    assert "Worst month" in labels and "Usual culprit" in labels
    at.select_slider(key="ov_cal_PB03").set_value(2020).run()
    assert not at.exception


def test_explore_calendar_year_switch():
    at = run("explore")
    key = [s.key for s in at.selectbox if s.key and s.key.startswith("ex_cal_")][0]
    years = at.selectbox(key=key).options
    at.selectbox(key=key).set_value(years[-1]).run()
    assert not at.exception


def test_calendar_places_days_correctly():
    import numpy as np
    import pandas as pd
    from app.components import calendar_fig
    one = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-07", "2024-12-31"]),
                        "aqi": [40.0, 450.0, 150.0]})
    z = np.array(calendar_fig(one, 2024).data[0].z, dtype=float)
    assert z[0, 0] == 0          # Mon 1 Jan 2024 -> Good (index 0), week 0
    assert z[6, 0] == 5          # Sun 7 Jan -> Severe (index 5), same week
    assert z[1, -1] == 2         # Tue 31 Dec -> Moderate, last week
    assert (~np.isnan(z)).sum() == 3  # only the 3 days with data are coloured


def test_punjab_city_chart_has_no_unknown_cities():
    at = run("punjab")
    assert not at.exception
    import json
    for chart in at.get("plotly_chart"):
        spec = json.loads(chart.proto.spec)
        for trace in spec.get("data", []):
            assert not any(str(y).startswith("Unknown") for y in trace.get("y", []) or [])
