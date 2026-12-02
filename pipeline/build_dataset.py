"""Build the daily, CPCB-scored dataset from the raw station CSVs.

Usage:
    python -m pipeline.build_dataset --raw /path/to/raw_csvs --out data

The raw folder holds one CSV per station (15-minute readings), grouped in
state folders, plus `stations.csv`. See README for where to download it.

What happens to every station file, in order:
  1. Sensor checks on the 15-minute readings (each removal is counted):
       - negative values; zeros for PM2.5, PM10 and CO
       - values at the logger ceiling (>= 999 µg/m³, CO >= 50 mg/m³)
       - "stuck" sensors: the exact same value repeated for 8+ hours
       - PM2.5 more than 5 µg/m³ above PM10 at the same moment (PM2.5 is a
         part of PM10, so this is physically impossible)
  2. Readings are averaged to hourly values.
  3. A pollutant counts for a day only if it has >= 16 valid hours (CPCB rule).
     PM2.5, PM10, NO2, SO2, NH3 use the 24-hour mean; CO and O3 use the
     highest 8-hour rolling mean of the day.
  4. Sub-indices and AQI are calculated with core.aqi (CPCB method).
Nothing is filled in. A missing day stays missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.aqi import POLLUTANTS, aqi_from_subindices, category, sub_index  # noqa: E402
from pipeline.stations import clean_stations, unknown_station  # noqa: E402

RAW_TO_NAME = {"pm2.5": "pm25", "pm10": "pm10", "no2": "no2", "so2": "so2",
               "co": "co", "ozone": "o3", "nh3": "nh3", "rh": "rh", "ws": "ws"}
DAILY_MEAN = ["pm25", "pm10", "no2", "so2", "nh3"]
EIGHT_HOUR = ["co", "o3"]
WEATHER = ["rh", "ws"]
MIN_HOURS = 16
STUCK_HOURS = 8
CEILING = 999.0
CO_CEILING = 50.0

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer",
           5: "Summer", 6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
           10: "Post-monsoon", 11: "Post-monsoon"}


def _stuck_mask(ts: pd.Series, values: pd.Series) -> pd.Series:
    """True where a value is part of an identical run lasting >= STUCK_HOURS."""
    v = values
    valid = v.notna()
    if valid.sum() == 0:
        return pd.Series(False, index=v.index)
    vv = v[valid]
    tt = ts[valid]
    run_id = (vv != vv.shift()).cumsum()
    g = tt.groupby(run_id)
    span = g.transform("max") - g.transform("min")
    length = g.transform("size")
    stuck = (span >= pd.Timedelta(hours=STUCK_HOURS)) & (length >= 4)
    out = pd.Series(False, index=v.index)
    out.loc[stuck.index] = stuck
    return out


def process_file(path: str) -> tuple[pd.DataFrame | None, dict]:
    code = Path(path).stem
    qc = {"station_code": code, "file": str(Path(path).parent.name) + "/" + Path(path).name}
    try:
        header = open(path, encoding="utf-8").readline().strip().split(",")
        use = [c for c in RAW_TO_NAME if c in header]
        tbl = pacsv.read_csv(
            path,
            convert_options=pacsv.ConvertOptions(
                include_columns=["timestamp", *use],
                column_types={c: "float64" for c in use},
            ),
        )
        df = tbl.to_pandas().rename(columns=RAW_TO_NAME)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        for c in [*POLLUTANTS, *WEATHER]:
            if c not in df.columns:
                df[c] = np.nan
        pols = POLLUTANTS
        qc["readings"] = int(len(df))
        qc["values_before_checks"] = int(df[pols].notna().sum().sum())

        # 1. sensor checks -------------------------------------------------
        bad = df[pols] < 0
        bad[["pm25", "pm10", "co"]] |= df[["pm25", "pm10", "co"]] == 0
        qc["removed_negative_or_zero"] = int(bad.sum().sum())
        df[pols] = df[pols].mask(bad)

        ceil = df[pols] >= CEILING
        ceil["co"] = df["co"] >= CO_CEILING
        qc["removed_ceiling"] = int(ceil.sum().sum())
        df[pols] = df[pols].mask(ceil)

        stuck_total = 0
        for c in pols:
            m = _stuck_mask(df["timestamp"], df[c])
            stuck_total += int(m.sum())
            df.loc[m, c] = np.nan
        qc["removed_stuck"] = stuck_total

        both = df["pm25"].notna() & df["pm10"].notna()
        swap = both & (df["pm25"] > df["pm10"] + 5)
        qc["removed_pm25_above_pm10"] = int(swap.sum()) * 2
        df.loc[swap, ["pm25", "pm10"]] = np.nan

        qc["values_after_checks"] = int(df[pols].notna().sum().sum())

        # 2. hourly means ----------------------------------------------------
        df["hour"] = df["timestamp"].dt.floor("h")
        hourly = df.groupby("hour")[[*pols, *WEATHER]].mean()
        hourly = hourly.asfreq("h")  # regular hourly grid for 8-hour windows
        day = hourly.index.normalize()

        # 3. daily values with the 16-hour rule ------------------------------
        counts = hourly.notna().groupby(day).sum()
        means = hourly.groupby(day).mean()
        daily = pd.DataFrame(index=means.index)
        for c in DAILY_MEAN + WEATHER:
            daily[c] = means[c].where(counts[c] >= MIN_HOURS)
        for c in EIGHT_HOUR:
            roll8 = hourly[c].rolling("8h", min_periods=6).mean()
            daily[c] = roll8.groupby(day).max().where(counts[c] >= MIN_HOURS)

        daily = daily.dropna(how="all", subset=pols)
        if daily.empty:
            qc.update(days_with_any_pollutant=0, days_with_aqi=0)
            return None, qc

        # 4. CPCB AQI --------------------------------------------------------
        sub = pd.DataFrame({c: sub_index(daily[c], c) for c in pols}, index=daily.index)
        res = aqi_from_subindices(sub)
        daily = daily.join(res)
        daily.index.name = "date"
        daily = daily.reset_index()
        daily["station_code"] = code

        qc["days_with_any_pollutant"] = int(len(daily))
        qc["days_with_aqi"] = int(daily["aqi"].notna().sum())
        qc["first_date"] = str(daily["date"].min().date())
        qc["last_date"] = str(daily["date"].max().date())
        return daily, qc
    except Exception as exc:  # logged, never silently skipped
        qc["error"] = f"{type(exc).__name__}: {exc}"
        qc["traceback"] = traceback.format_exc(limit=3)
        return None, qc


def build(raw: Path, out: Path, workers: int = 2) -> None:
    t0 = time.time()
    files = sorted(str(p) for p in raw.glob("*/*.csv"))
    print(f"Found {len(files)} station files under {raw}")

    frames, qcs = [], []
    with Pool(workers) as pool:
        for i, (frame, qc) in enumerate(pool.imap_unordered(process_file, files, chunksize=4), 1):
            qcs.append(qc)
            if frame is not None:
                frames.append(frame)
            if "error" in qc:
                print(f"  ERROR in {qc['file']}: {qc['error']}")
            if i % 50 == 0:
                print(f"  {i}/{len(files)} files  ({time.time() - t0:.0f}s)")

    data = pd.concat(frames, ignore_index=True)

    stations_raw = pd.read_csv(raw / "stations.csv")
    stations = clean_stations(stations_raw)
    missing = sorted(set(data["station_code"]) - set(stations["station_code"]))
    if missing:
        print(f"  {len(missing)} data file(s) without metadata: {missing}")
        stations = pd.concat([stations, pd.DataFrame([unknown_station(c) for c in missing])],
                             ignore_index=True)
    stations = stations[stations["station_code"].isin(data["station_code"])]

    data = data.merge(stations[["station_code", "city", "state"]], on="station_code", how="left")
    data["year"] = data["date"].dt.year.astype("int16")
    data["month"] = data["date"].dt.month.astype("int8")
    data["season"] = data["month"].map(SEASONS)
    data["category"] = category(data["aqi"]).values

    float_cols = [*POLLUTANTS, *WEATHER, "aqi"]
    data[float_cols] = data[float_cols].astype("float32")
    data["n_pollutants"] = data["n_pollutants"].astype("int8")
    for c in ["station_code", "city", "state", "season", "category", "dominant"]:
        data[c] = data[c].astype("category")
    data = data.sort_values(["station_code", "date"]).reset_index(drop=True)
    cols = ["date", "station_code", "city", "state", "year", "month", "season",
            *POLLUTANTS, *WEATHER, "aqi", "category", "dominant", "n_pollutants"]
    data = data[cols]

    # station summary ---------------------------------------------------------
    per = data.groupby("station_code", observed=True).agg(
        first_date=("date", "min"), last_date=("date", "max"),
        days_with_aqi=("aqi", "count"), median_aqi=("aqi", "median"))
    stations = stations.merge(per.reset_index(), on="station_code", how="left")

    qc = pd.DataFrame(qcs).sort_values("station_code")
    out.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out / "aqi_daily.parquet", index=False, compression="zstd")
    stations.to_csv(out / "stations_clean.csv", index=False)
    qc.drop(columns=["traceback"], errors="ignore").to_csv(out / "quality_by_station.csv", index=False)

    num = qc.select_dtypes("number").sum()
    summary = {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "files": len(files),
        "files_with_errors": int(qc["error"].notna().sum()) if "error" in qc else 0,
        "stations_with_data": int(data["station_code"].nunique()),
        "stations_with_known_location": int(stations["location_known"].sum()),
        "cities": int(data.loc[~data["city"].astype(str).str.startswith("Unknown"), "city"].nunique()),
        "states": int(data.loc[data["state"] != "Unassigned", "state"].nunique()),
        "raw_readings": int(num.get("readings", 0)),
        "values_before_checks": int(num.get("values_before_checks", 0)),
        "removed_negative_or_zero": int(num.get("removed_negative_or_zero", 0)),
        "removed_ceiling": int(num.get("removed_ceiling", 0)),
        "removed_stuck": int(num.get("removed_stuck", 0)),
        "removed_pm25_above_pm10": int(num.get("removed_pm25_above_pm10", 0)),
        "values_after_checks": int(num.get("values_after_checks", 0)),
        "station_days_with_any_pollutant": int(len(data)),
        "station_days_with_aqi": int(data["aqi"].notna().sum()),
        "first_date": str(data["date"].min().date()),
        "last_date": str(data["date"].max().date()),
        "state_fixes": stations["state_source"].value_counts(dropna=False).rename(str).to_dict(),
    }
    (out / "quality_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Done in {time.time() - t0:.0f}s -> {out / 'aqi_daily.parquet'} "
          f"({os.path.getsize(out / 'aqi_daily.parquet') / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True, help="folder with state folders + stations.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    args = ap.parse_args()
    build(args.raw, args.out, args.workers)
