"""Integrity of the shipped dataset, and the metric functions on known inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import metrics as m
from core.aqi import category

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/aqi_daily.parquet"


@pytest.fixture(scope="module")
def daily():
    if not DATA.exists():
        pytest.skip("dataset not built")
    return pd.read_parquet(DATA)


def test_one_row_per_station_day(daily):
    assert not daily.duplicated(["station_code", "date"]).any()


def test_aqi_range_and_rules(daily):
    s = daily[daily["aqi"].notna()]
    assert s["aqi"].between(0, 500).all()
    assert (s["n_pollutants"] >= 3).all()
    assert s[["pm25", "pm10"]].notna().any(axis=1).all()
    assert (category(s["aqi"]).values == s["category"].astype(str).values).all()


def test_no_imputed_constant(daily):
    # version 1 filled gaps with the national median 42.96; no value may dominate like that
    top_share = daily["pm25"].round(2).value_counts(normalize=True).iloc[0]
    assert top_share < 0.01


def test_no_unknown_city_in_city_ranking(daily):
    cr = m.city_ranking(daily)
    assert not cr["city"].astype(str).str.startswith("Unknown").any()
    assert not cr["city"].astype(str).str.fullmatch(r"[A-Z]+PCB|PCBA|CECB|IMD|JMC").any()


def test_files_small_enough_for_github():
    for p in list((ROOT / "data").glob("*")) + list((ROOT / "models").glob("*")):
        assert p.stat().st_size < 95 * 1024 * 1024, p


def test_quality_summary_consistent(daily):
    q = json.loads((ROOT / "data/quality_summary.json").read_text())
    assert q["files_with_errors"] == 0
    assert q["station_days_with_aqi"] == int(daily["aqi"].notna().sum())
    assert q["values_after_checks"] <= q["values_before_checks"]


def make_toy():
    rows = []
    for year in (2020, 2021, 2022):
        for code, base in (("A", 100), ("B", 200)):
            for day in range(250):
                rows.append({"station_code": code, "year": year, "aqi": float(base + year - 2020),
                             "city": "X", "state": "S", "season": "Winter", "month": 1,
                             "category": "Moderate", "dominant": "pm25"})
    # station C only appears in 2022 and is very clean
    for day in range(250):
        rows.append({"station_code": "C", "year": 2022, "aqi": 20.0, "city": "Y", "state": "S",
                     "season": "Winter", "month": 1, "category": "Good", "dominant": "pm10"})
    return pd.DataFrame(rows)


def test_fixed_panel_ignores_new_stations():
    toy = make_toy()
    panel, n = m.fixed_panel_trend(toy, 2020, 2022)
    assert n == 2
    assert list(panel["aqi"].round(1)) == [150.0, 151.0, 152.0]
    allst = m.yearly_trend(toy)
    # the naive all-station line drops in 2022 only because clean station C joined
    assert allst.loc[allst["year"] == 2022, "aqi"].iloc[0] < 150


def test_filter_and_kpis():
    toy = make_toy()
    f = m.filter_data(toy, (2022, 2022), "S", "Winter")
    assert set(f["year"]) == {2022}
    k = m.kpis(f)
    assert k["stations"] == 3 and k["station_days"] == 750
    assert m.kpis(m.filter_data(toy, (2010, 2011)))["stations"] == 0


def test_indian_number_format():
    from app.components import fmt_int
    assert fmt_int(754118) == "7,54,118"
    assert fmt_int(71862029) == "7,18,62,029"
    assert fmt_int(999) == "999"
