"""Features for the next-day AQI forecast.

Every feature for target day t+1 uses only information available at the end
of day t (today's readings and earlier) plus facts about the station and the
calendar. Lags are taken on a continuous calendar, so "yesterday" really is
the day before even when a station has gaps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TODAY_POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
WEATHER = ["rh", "ws"]
STATIC = ["latitude", "longitude", "elevation_m", "coastal_proximity",
          "valley_factor", "topo_complexity"]

FEATURES = [
    "aqi_today", "aqi_yesterday", "aqi_2days_ago", "aqi_mean_3d", "aqi_mean_7d",
    "aqi_change_1d",
    *[f"{p}_today" for p in TODAY_POLLUTANTS],
    *[f"{w}_today" for w in WEATHER],
    "target_month", "target_dow", "target_doy_sin", "target_doy_cos",
    "station_typical_aqi",
    *STATIC,
]

FEATURE_LABELS = {
    "aqi_today": "Today's AQI", "aqi_yesterday": "Yesterday's AQI",
    "aqi_2days_ago": "AQI 2 days ago", "aqi_mean_3d": "3-day average AQI",
    "aqi_mean_7d": "7-day average AQI", "aqi_change_1d": "Change since yesterday",
    "pm25_today": "Today's PM2.5", "pm10_today": "Today's PM10", "no2_today": "Today's NO₂",
    "so2_today": "Today's SO₂", "co_today": "Today's CO", "o3_today": "Today's ozone",
    "rh_today": "Today's humidity", "ws_today": "Today's wind speed",
    "target_month": "Month", "target_dow": "Day of week",
    "target_doy_sin": "Time of year (sin)", "target_doy_cos": "Time of year (cos)",
    "station_typical_aqi": "Station's typical AQI", "latitude": "Latitude",
    "longitude": "Longitude", "elevation_m": "Elevation", "coastal_proximity": "Coastal proximity",
    "valley_factor": "Valley factor", "topo_complexity": "Terrain complexity",
}


def station_typical(train: pd.DataFrame) -> pd.Series:
    """Median AQI per station, from training rows only (no leakage)."""
    return train.groupby("station_code", observed=True)["aqi"].median()


def make_frame(daily: pd.DataFrame, stations: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """One row per station-day t with features from day <= t and target = AQI on t+1.

    `station_typical_aqi` is added later (it must come from training years only).
    """
    cols = ["date", "station_code", "aqi", *TODAY_POLLUTANTS, *WEATHER]
    d = daily[cols].copy()
    d["station_code"] = d["station_code"].astype(str)
    out = []
    for code, g in d.groupby("station_code", sort=False):
        g = g.set_index("date").sort_index()
        g = g.asfreq("D")  # continuous calendar: gaps become NaN rows
        f = pd.DataFrame(index=g.index)
        f["station_code"] = code
        f["aqi_today"] = g["aqi"]
        f["aqi_yesterday"] = g["aqi"].shift(1)
        f["aqi_2days_ago"] = g["aqi"].shift(2)
        f["aqi_mean_3d"] = g["aqi"].rolling(3, min_periods=2).mean()
        f["aqi_mean_7d"] = g["aqi"].rolling(7, min_periods=3).mean()
        f["aqi_change_1d"] = f["aqi_today"] - f["aqi_yesterday"]
        for p in TODAY_POLLUTANTS + WEATHER:
            f[f"{p}_today"] = g[p]
        f["target"] = g["aqi"].shift(-1)
        out.append(f)
    f = pd.concat(out)
    f.index.name = "date"
    f = f.reset_index()
    f["target_date"] = f["date"] + pd.Timedelta(days=1)
    keep = f["aqi_today"].notna()
    if require_target:
        keep &= f["target"].notna()
    f = f[keep].copy()
    add_calendar(f)
    meta = stations.assign(station_code=stations["station_code"].astype(str))
    f = f.merge(meta[["station_code", *STATIC]], on="station_code", how="left")
    return f.reset_index(drop=True)


def add_calendar(f: pd.DataFrame) -> None:
    td = pd.to_datetime(f["target_date"])
    doy = td.dt.dayofyear
    f["target_month"] = td.dt.month
    f["target_dow"] = td.dt.dayofweek
    f["target_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["target_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)


def single_row(station: dict, profile: pd.DataFrame, target_date: pd.Timestamp,
               aqi_today: float, pm25: float | None, pm10: float | None,
               aqi_yesterday: float | None = None) -> pd.DataFrame:
    """Feature row for the "Try it" form.

    Values the form does not ask for are taken from the station's typical
    level for that month (`profile`: station x month medians from training).
    """
    month = target_date.month
    p = profile[(profile["station_code"] == station["station_code"]) & (profile["month"] == month)]
    typ = p.iloc[0] if len(p) else None

    def typical(col):
        return float(typ[col]) if typ is not None and pd.notna(typ[col]) else np.nan

    y = aqi_yesterday if aqi_yesterday is not None else aqi_today
    row = {
        "aqi_today": aqi_today, "aqi_yesterday": y, "aqi_2days_ago": y,
        "aqi_mean_3d": (aqi_today + 2 * y) / 3, "aqi_mean_7d": (aqi_today + 6 * y) / 7,
        "aqi_change_1d": aqi_today - y,
        "pm25_today": pm25 if pm25 is not None else typical("pm25"),
        "pm10_today": pm10 if pm10 is not None else typical("pm10"),
        "no2_today": typical("no2"), "so2_today": typical("so2"),
        "co_today": typical("co"), "o3_today": typical("o3"),
        "rh_today": typical("rh"), "ws_today": typical("ws"),
        "target_date": target_date,
        "station_typical_aqi": station.get("station_typical_aqi", np.nan),
    }
    for s in STATIC:
        row[s] = station.get(s, np.nan)
    f = pd.DataFrame([row])
    add_calendar(f)
    return f[FEATURES].astype("float64")
