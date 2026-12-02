"""No data leakage in the forecast features, and the saved models are sane."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.features import FEATURES, make_frame, single_row

ROOT = Path(__file__).resolve().parents[1]


def toy_daily():
    dates = pd.date_range("2022-01-01", periods=10, freq="D").delete(5)  # gap on day 6
    aqi = np.arange(100, 110, dtype=float)
    aqi = np.delete(aqi, 5)
    d = pd.DataFrame({"date": dates, "station_code": "S1", "aqi": aqi})
    for c in ["pm25", "pm10", "no2", "so2", "co", "o3", "rh", "ws"]:
        d[c] = aqi / 2
    stations = pd.DataFrame({"station_code": ["S1"], "latitude": [30.0], "longitude": [75.0],
                             "elevation_m": [200], "coastal_proximity": [0.0], "valley_factor": [0.1],
                             "topo_complexity": [0.2]})
    return d, stations


def test_lags_follow_the_calendar_and_target_is_next_day():
    d, s = toy_daily()
    f = make_frame(d, s).set_index("date")
    # target is always the next calendar day's AQI
    assert (f["target_date"] - f.index == pd.Timedelta(days=1)).all()
    row = f.loc["2022-01-03"]
    assert row["aqi_today"] == 102 and row["aqi_yesterday"] == 101 and row["target"] == 103
    # the day before the gap has no target, the day after the gap has no "yesterday"
    assert pd.Timestamp("2022-01-05") not in f.index
    assert np.isnan(f.loc["2022-01-07", "aqi_yesterday"])


def test_features_never_use_the_target_day():
    d, s = toy_daily()
    f = make_frame(d, s)
    for col in ["aqi_today", "aqi_yesterday", "aqi_2days_ago", "aqi_mean_3d", "aqi_mean_7d"]:
        assert not (f[col] == f["target"]).all(), col
    # with AQI rising by 1 a day, every feature must be below tomorrow's value
    has = f["aqi_mean_7d"].notna()
    assert has.sum() >= 4
    assert (f.loc[has, "aqi_mean_7d"] < f.loc[has, "target"]).all()
    assert (f["aqi_today"] == f["target"] - 1).all()


def test_single_row_has_all_features():
    prof = pd.DataFrame({"station_code": ["S1"], "month": [11], "pm25": [80.0], "pm10": [150.0],
                         "no2": [30.0], "so2": [10.0], "co": [1.0], "o3": [40.0], "rh": [60.0],
                         "ws": [1.0], "aqi": [200.0]})
    row = single_row({"station_code": "S1", "latitude": 30.0}, prof, pd.Timestamp("2024-11-11"), 210, 90, 160)
    assert list(row.columns) == FEATURES
    assert row["target_month"].iloc[0] == 11


@pytest.mark.skipif(not (ROOT / "models/forecast_meta.json").exists(), reason="models not built")
def test_model_beats_baselines_on_2024():
    meta = json.loads((ROOT / "models/forecast_meta.json").read_text())
    sc = meta["test_scores"]
    assert sc["model"]["mae"] < sc["persistence"]["mae"] < sc["climatology"]["mae"]
    assert meta["split"]["test"] == "2024"
    preds = pd.read_parquet(ROOT / "models/forecast_test_predictions.parquet")
    assert pd.to_datetime(preds["date"]).dt.year.eq(2024).all()
    assert preds["forecast"].between(0, 500).all()


@pytest.mark.skipif(not (ROOT / "models/cluster_meta.json").exists(), reason="models not built")
def test_clusters_cover_every_profiled_station_once():
    cl = pd.read_csv(ROOT / "models/station_clusters.csv")
    meta = json.loads((ROOT / "models/cluster_meta.json").read_text())
    assert cl["station_code"].is_unique
    assert len(cl) == meta["stations_clustered"]
    assert cl["cluster"].nunique() == meta["chosen_k"]
