"""CPCB (India) National Air Quality Index.

Each pollutant gets its own sub-index from the CPCB breakpoint table.
The day's AQI is the highest sub-index, provided that at least three
pollutants were measured and one of them is PM2.5 or PM10.
The index is capped at 500 (the top of the CPCB scale).

Averaging periods (applied in pipeline.build_dataset):
  PM2.5, PM10, NO2, SO2, NH3 : 24-hour mean
  CO, O3                     : maximum 8-hour mean of the day
Units: µg/m³ for everything except CO, which is mg/m³.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Concentration breakpoints for the AQI values 0, 50, 100, 200, 300, 400, 500.
# The last value is the upper end of the "Severe" band used to extend the
# scale; anything above it is capped at 500.
AQI_POINTS = [0, 50, 100, 200, 300, 400, 500]

BREAKPOINTS: dict[str, list[float]] = {
    "pm25": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "no2": [0, 40, 80, 180, 280, 400, 520],
    "so2": [0, 40, 80, 380, 800, 1600, 2400],
    "co": [0, 1, 2, 10, 17, 34, 51],
    "o3": [0, 50, 100, 168, 208, 748, 1287],
    "nh3": [0, 200, 400, 800, 1200, 1800, 2400],
}

POLLUTANTS = list(BREAKPOINTS)

POLLUTANT_LABELS = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "NO₂",
    "so2": "SO₂",
    "co": "CO",
    "o3": "Ozone",
    "nh3": "NH₃",
}

CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_UPPER = [50, 100, 200, 300, 400, 500]
CATEGORY_RANGES = ["0–50", "51–100", "101–200", "201–300", "301–400", "401–500"]
CATEGORY_COLORS = {
    "Good": "#2E8B57",
    "Satisfactory": "#8DBF3F",
    "Moderate": "#E5B92E",
    "Poor": "#EE8A2A",
    "Very Poor": "#D3362D",
    "Severe": "#8E1B1B",
}
HEALTH_ADVICE = {
    "Good": "Minimal impact.",
    "Satisfactory": "Minor breathing discomfort for sensitive people.",
    "Moderate": "Breathing discomfort for people with lung or heart disease, children and older adults.",
    "Poor": "Breathing discomfort for most people on prolonged exposure.",
    "Very Poor": "Respiratory illness on prolonged exposure.",
    "Severe": "Affects healthy people and seriously impacts those with existing diseases.",
}

MIN_POLLUTANTS = 3


def sub_index(values, pollutant: str) -> np.ndarray:
    """Sub-index for one pollutant. NaN stays NaN; negatives are invalid (NaN)."""
    bp = BREAKPOINTS[pollutant]
    x = np.asarray(values, dtype="float64")
    out = np.interp(x, bp, AQI_POINTS)
    out = np.where(x > bp[-1], 500.0, out)
    out = np.where(np.isnan(x) | (x < 0), np.nan, out)
    return out


def aqi_from_subindices(sub: pd.DataFrame) -> pd.DataFrame:
    """Combine a frame of sub-indices (one column per pollutant) into AQI.

    Returns columns: aqi, dominant, n_pollutants.
    """
    cols = [c for c in POLLUTANTS if c in sub.columns]
    s = sub[cols]
    n = s.notna().sum(axis=1)
    has_pm = s[[c for c in ("pm25", "pm10") if c in cols]].notna().any(axis=1)
    valid = (n >= MIN_POLLUTANTS) & has_pm
    aqi = s.max(axis=1, skipna=True).where(valid).clip(upper=500).round()
    dominant = s.fillna(-1).idxmax(axis=1).where(valid)
    return pd.DataFrame({"aqi": aqi, "dominant": dominant, "n_pollutants": n})


def category(aqi) -> pd.Series:
    """CPCB category name for each AQI value (NaN stays NaN)."""
    a = pd.Series(aqi, dtype="float64")
    cat = pd.cut(a, bins=[-0.1, 50, 100, 200, 300, 400, 500], labels=CATEGORIES)
    return cat.astype("object").where(a.notna())


def category_of(value: float) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    for name, upper in zip(CATEGORIES, CATEGORY_UPPER):
        if value <= upper:
            return name
    return "Severe"
