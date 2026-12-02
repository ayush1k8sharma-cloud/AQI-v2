import numpy as np
import pandas as pd
import pytest

from core.aqi import BREAKPOINTS, aqi_from_subindices, category, category_of, sub_index


@pytest.mark.parametrize("conc, expected", [
    (0, 0), (30, 50), (45, 75), (60, 100), (90, 200), (120, 300), (250, 400), (380, 500),
])
def test_pm25_breakpoints(conc, expected):
    assert sub_index([conc], "pm25")[0] == pytest.approx(expected)


@pytest.mark.parametrize("pollutant, conc, expected", [
    ("pm10", 100, 100), ("pm10", 250, 200), ("pm10", 350, 300), ("pm10", 430, 400),
    ("no2", 80, 100), ("no2", 180, 200), ("so2", 380, 200), ("co", 2, 100), ("co", 10, 200),
    ("o3", 100, 100), ("o3", 168, 200), ("nh3", 400, 100), ("nh3", 800, 200),
])
def test_other_breakpoints(pollutant, conc, expected):
    assert sub_index([conc], pollutant)[0] == pytest.approx(expected)


def test_capped_at_500_and_invalid_values():
    out = sub_index([10_000, np.nan, -5], "pm25")
    assert out[0] == 500
    assert np.isnan(out[1]) and np.isnan(out[2])


def test_breakpoints_strictly_increasing():
    for p, bp in BREAKPOINTS.items():
        assert all(a < b for a, b in zip(bp, bp[1:])), p


def test_aqi_is_max_subindex_and_needs_three_pollutants_with_pm():
    sub = pd.DataFrame({
        "pm25": [120.0, 80.0, np.nan, 50.0],
        "pm10": [90.0, np.nan, np.nan, np.nan],
        "no2": [40.0, 300.0, 100.0, np.nan],
        "so2": [np.nan, 20.0, 100.0, np.nan],
        "co": [np.nan, np.nan, 100.0, 10.0],
        "o3": [np.nan, np.nan, np.nan, np.nan],
        "nh3": [np.nan, np.nan, np.nan, np.nan],
    })
    res = aqi_from_subindices(sub)
    assert res.loc[0, "aqi"] == 120 and res.loc[0, "dominant"] == "pm25"
    assert res.loc[1, "aqi"] == 300 and res.loc[1, "dominant"] == "no2"
    assert np.isnan(res.loc[2, "aqi"])  # 3 pollutants but no PM
    assert np.isnan(res.loc[3, "aqi"])  # PM present but only 2 pollutants


@pytest.mark.parametrize("value, cat", [
    (0, "Good"), (50, "Good"), (51, "Satisfactory"), (100, "Satisfactory"), (101, "Moderate"),
    (200, "Moderate"), (201, "Poor"), (300, "Poor"), (301, "Very Poor"), (400, "Very Poor"),
    (401, "Severe"), (500, "Severe"),
])
def test_category_boundaries(value, cat):
    assert category_of(value) == cat
    assert category([value]).iloc[0] == cat
