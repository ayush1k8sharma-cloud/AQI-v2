"""Every number the dashboard shows is calculated here, from the data.

All functions are plain pandas so they can be tested without Streamlit.
`df` is always (a filtered slice of) data/aqi_daily.parquet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.aqi import CATEGORIES, POLLUTANT_LABELS

LIMITED_DATA_STATIONS = 20  # years with fewer stations are flagged on charts
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# National Ambient Air Quality Standards (India), daily / 8-hour limits
NAAQS = {"pm25": 60, "pm10": 100, "no2": 80, "so2": 80, "co": 2, "o3": 100, "nh3": 400}


def scored(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["aqi"].notna()]


def filter_data(df: pd.DataFrame, years: tuple[int, int] | None = None,
                state: str | None = None, season: str | None = None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if years:
        m &= df["year"].between(years[0], years[1])
    if state and state != "All India":
        m &= df["state"] == state
    if season and season != "All seasons":
        m &= df["season"] == season
    return df[m]


def is_known_city(city: pd.Series) -> pd.Series:
    return ~city.astype(str).str.startswith("Unknown")


def kpis(df: pd.DataFrame) -> dict:
    s = scored(df)
    if s.empty:
        return {"stations": 0, "cities": 0, "station_days": 0, "median_aqi": np.nan,
                "poor_or_worse": np.nan, "top_pollutant": None, "top_pollutant_share": np.nan}
    dom = s["dominant"].value_counts(normalize=True)
    return {
        "stations": int(s["station_code"].nunique()),
        "cities": int(s.loc[is_known_city(s["city"]), "city"].nunique()),
        "station_days": int(len(s)),
        "median_aqi": float(s["aqi"].median()),
        "poor_or_worse": float(s["category"].isin(["Poor", "Very Poor", "Severe"]).mean()),
        "top_pollutant": POLLUTANT_LABELS.get(str(dom.index[0]), str(dom.index[0])),
        "top_pollutant_share": float(dom.iloc[0]),
    }


def category_shares(df: pd.DataFrame) -> pd.DataFrame:
    s = scored(df)
    share = s["category"].value_counts(normalize=True).reindex(CATEGORIES, fill_value=0)
    return share.rename("share").rename_axis("category").reset_index()


def dominant_shares(df: pd.DataFrame) -> pd.DataFrame:
    s = scored(df)
    share = s["dominant"].astype(str).value_counts(normalize=True)
    out = share.rename("share").rename_axis("pollutant").reset_index()
    out["label"] = out["pollutant"].map(POLLUTANT_LABELS)
    return out


def station_year_means(df: pd.DataFrame, min_days: int = 120) -> pd.DataFrame:
    """Mean AQI per station per year, for station-years with enough days."""
    s = scored(df)
    g = s.groupby(["station_code", "year"], observed=True)["aqi"].agg(["mean", "size"])
    return g[g["size"] >= min_days].reset_index()


def yearly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Each station counts once per year (average of station-year means)."""
    sy = station_year_means(df)
    out = sy.groupby("year").agg(aqi=("mean", "mean"), stations=("station_code", "nunique"))
    out["limited_data"] = out["stations"] < LIMITED_DATA_STATIONS
    return out.reset_index()


def fixed_panel_trend(df: pd.DataFrame, start: int, end: int, min_days: int = 200) -> tuple[pd.DataFrame, int]:
    """Trend using only stations with >= min_days scored days in *every* year start..end."""
    sy = station_year_means(df, min_days=min_days)
    sy = sy[sy["year"].between(start, end)]
    years_needed = end - start + 1
    n_years = sy.groupby("station_code")["year"].nunique()
    panel = n_years[n_years == years_needed].index
    out = sy[sy["station_code"].isin(panel)].groupby("year")["mean"].mean().rename("aqi").reset_index()
    return out, int(len(panel))


def monthly_profile(df: pd.DataFrame) -> pd.DataFrame:
    s = scored(df)
    out = s.groupby("month")["aqi"].median().reindex(range(1, 13)).rename("aqi").reset_index()
    out["month_name"] = MONTH_NAMES
    return out


def year_month_matrix(df: pd.DataFrame) -> pd.DataFrame:
    s = scored(df)
    return s.pivot_table(index="year", columns="month", values="aqi", aggfunc="median")


def state_ranking(df: pd.DataFrame, min_days: int = 365) -> pd.DataFrame:
    s = scored(df)
    g = s.groupby("state", observed=True).agg(median_aqi=("aqi", "median"),
                                              stations=("station_code", "nunique"),
                                              days=("aqi", "size"))
    g = g[(g["days"] >= min_days) & (g.index != "Unassigned")]
    return g.sort_values("median_aqi", ascending=False).reset_index()


def city_ranking(df: pd.DataFrame, min_days: int = 365) -> pd.DataFrame:
    s = scored(df)
    s = s[is_known_city(s["city"])]
    g = s.groupby(["city", "state"], observed=True).agg(median_aqi=("aqi", "median"),
                                                        stations=("station_code", "nunique"),
                                                        days=("aqi", "size"))
    g = g[g["days"] >= min_days]
    return g.sort_values("median_aqi", ascending=False).reset_index()


def station_means(df: pd.DataFrame, stations: pd.DataFrame, min_days: int = 90) -> pd.DataFrame:
    s = scored(df)
    g = s.groupby("station_code", observed=True)["aqi"].agg(
        mean_aqi="mean", median_aqi="median", days="size").reset_index()
    g = g[g["days"] >= min_days]
    st = stations.assign(station_code=stations["station_code"].astype(str))
    g["station_code"] = g["station_code"].astype(str)
    g = g.merge(st, on="station_code", how="left")
    return g[g["location_known"].fillna(False).astype(bool)]


def dominant_by_season(df: pd.DataFrame) -> pd.DataFrame:
    s = scored(df)
    t = pd.crosstab(s["season"].astype(str), s["dominant"].astype(str), normalize="index")
    t = t.reindex([x for x in SEASON_ORDER if x in t.index])
    return t


def exceedance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p, limit in NAAQS.items():
        v = df[p].dropna()
        if len(v):
            rows.append({"pollutant": POLLUTANT_LABELS[p], "limit": limit,
                         "days_measured": int(len(v)), "share_above": float((v > limit).mean())})
    return pd.DataFrame(rows)


def coverage_by_year(df: pd.DataFrame) -> pd.DataFrame:
    s = scored(df)
    out = s.groupby("year").agg(stations=("station_code", "nunique"), station_days=("aqi", "size"))
    out["limited_data"] = out["stations"] < LIMITED_DATA_STATIONS
    return out.reset_index()


def findings(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Short findings written from whatever slice of data is selected."""
    s = scored(df)
    out: list[tuple[str, str]] = []
    if len(s) < 500:
        return out
    prof = monthly_profile(s).dropna()
    if len(prof) >= 6:
        worst = prof.loc[prof["aqi"].idxmax()]
        best = prof.loc[prof["aqi"].idxmin()]
        out.append((f"{worst['month_name']} is the worst month",
                    f"Median AQI in {worst['month_name']} is {worst['aqi']:.0f}, "
                    f"{worst['aqi'] / best['aqi']:.1f}× the {best['month_name']} median of {best['aqi']:.0f}."))
    ds = dominant_by_season(s)
    if {"Winter", "Monsoon"} <= set(ds.index) and ds.shape[1]:
        w, m = ds.loc["Winter"].idxmax(), ds.loc["Summer"].idxmax() if "Summer" in ds.index else None
        txt = f"In winter, {POLLUTANT_LABELS.get(w, w)} sets the AQI on {ds.loc['Winter', w]:.0%} of days"
        if m:
            txt += f"; in summer, {POLLUTANT_LABELS.get(m, m)} leads ({ds.loc['Summer', m]:.0%})."
        else:
            txt += "."
        out.append(("Different seasons, different culprits", txt))
    k = kpis(s)
    out.append(("How often the air is bad",
                f"{k['poor_or_worse']:.0%} of station-days were Poor, Very Poor or Severe "
                f"— about {round(k['poor_or_worse'] * 30)} days a month."))
    return out
