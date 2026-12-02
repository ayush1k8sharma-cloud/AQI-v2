"""The pipeline on small synthetic station files with known answers."""

import numpy as np
import pandas as pd
import pytest

from pipeline.build_dataset import process_file
from pipeline.stations import PLACEHOLDER_COORD, clean_stations


def write_station(tmp_path, rows, name="TS01.csv"):
    folder = tmp_path / "Test_State"
    folder.mkdir(exist_ok=True)
    path = folder / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def readings(day, hours, **values):
    """15-minute readings for the given hours of one day, with constant values."""
    ts = [pd.Timestamp(day) + pd.Timedelta(hours=h, minutes=mm) for h in hours for mm in (0, 15, 30, 45)]
    out = {"timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in ts]}
    for k, v in values.items():
        out[k] = v if isinstance(v, list) else [v] * len(ts)
    return out


def test_daily_mean_and_cpcb_aqi(tmp_path):
    # PM2.5 alternates 40/80 so values are never "stuck"; mean = 60 -> sub-index 100
    n = 24 * 4
    pm25 = [40.0, 80.0] * (n // 2)
    pm10 = [150.0, 151.0] * (n // 2)          # mean 150.5 -> sub-index 133.7
    no2 = [20.0, 21.0] * (n // 2)
    path = write_station(tmp_path, readings("2024-01-01", range(24), **{"pm2.5": pm25, "pm10": pm10, "no2": no2}))
    daily, qc = process_file(path)
    assert "error" not in qc
    row = daily.iloc[0]
    assert row["pm25"] == pytest.approx(60)
    assert row["aqi"] == round(100 + (150.5 - 100) * 100 / 150)
    assert row["dominant"] == "pm10"
    assert row["n_pollutants"] == 3


def test_day_with_less_than_16_hours_is_not_scored(tmp_path):
    n = 15 * 4
    path = write_station(tmp_path, readings("2024-01-01", range(15),
                                            **{"pm2.5": [40.0, 41.0] * (n // 2), "pm10": [90.0, 91.0] * (n // 2),
                                               "no2": [20.0, 21.0] * (n // 2)}))
    daily, qc = process_file(path)
    assert daily is None or daily["aqi"].isna().all()
    assert qc["days_with_aqi"] == 0


def test_nothing_is_filled_in(tmp_path):
    # day 1 complete, day 2 missing entirely, day 3 complete
    n = 24 * 4
    vals = {"pm2.5": [40.0, 41.0] * (n // 2), "pm10": [90.0, 91.0] * (n // 2), "no2": [20.0, 21.0] * (n // 2)}
    d1, d3 = readings("2024-01-01", range(24), **vals), readings("2024-01-03", range(24), **vals)
    rows = {k: d1[k] + d3[k] for k in d1}
    daily, _ = process_file(write_station(tmp_path, rows))
    assert list(daily["date"].dt.day) == [1, 3]


def test_sensor_checks(tmp_path):
    n = 24 * 4
    pm25 = [40.0, 41.0] * (n // 2)
    pm25[0] = -3.0                      # negative
    pm25[1] = 999.99                    # logger ceiling
    pm10 = [90.0, 91.0] * (n // 2)
    pm25[2], pm10[2] = 200.0, 100.0     # PM2.5 above PM10 -> both removed
    no2 = [55.0] * n                    # stuck for 24 h -> removed
    so2 = [10.0, 11.0] * (n // 2)
    path = write_station(tmp_path, readings("2024-01-01", range(24),
                                            **{"pm2.5": pm25, "pm10": pm10, "no2": no2, "so2": so2}))
    daily, qc = process_file(path)
    assert qc["removed_negative_or_zero"] == 1
    assert qc["removed_ceiling"] == 1
    assert qc["removed_pm25_above_pm10"] == 2
    assert qc["removed_stuck"] == n
    assert np.isnan(daily.iloc[0]["no2"])
    assert daily.iloc[0]["pm25"] < 45  # 200 and 999.99 never reached the mean


def test_eight_hour_max_for_ozone(tmp_path):
    n = 24 * 4
    o3 = [20.0, 21.0] * (n // 2)
    for i in range(12 * 4, 20 * 4):     # 12:00-20:00 high ozone
        o3[i] = 150.0 + (i % 2)
    vals = {"pm2.5": [40.0, 41.0] * (n // 2), "pm10": [90.0, 91.0] * (n // 2), "ozone": o3}
    daily, _ = process_file(write_station(tmp_path, readings("2024-06-01", range(24), **vals)))
    assert daily.iloc[0]["o3"] == pytest.approx(150.5)  # 8-hour max, not the 24-h mean (~57)


def test_bad_file_is_logged_not_silently_skipped(tmp_path):
    folder = tmp_path / "Test_State"
    folder.mkdir()
    path = folder / "BAD1.csv"
    path.write_text("timestamp,pm2.5\nnot-a-date,abc\n")
    daily, qc = process_file(str(path))
    assert daily is None
    assert "error" in qc or qc.get("days_with_any_pollutant") == 0


def test_station_fixes():
    raw = pd.DataFrame({
        "station_code": ["PB01", "UN10", "UN20", "UN30", "UN40", "UN40"],
        "city": ["Amritsar", "Aizawl", "HSPCB", "IMD", "RSPCB", "APPCB"],
        "state_code": ["PB", "UN", "UN", "UN", "UN", "UN"],
        "latitude": [31.6, 23.7, PLACEHOLDER_COORD[0], 20.0, PLACEHOLDER_COORD[0], PLACEHOLDER_COORD[0]],
        "longitude": [74.9, 92.7, PLACEHOLDER_COORD[1], 80.0, PLACEHOLDER_COORD[1], PLACEHOLDER_COORD[1]],
        "elevation_m": 1, "topo_complexity": 0.1, "coastal_proximity": 0.0, "valley_factor": 0.1,
        "pin_code": 1, "id": range(6),
    })
    s = clean_stations(raw).set_index("station_code")
    assert s.loc["PB01", "state"] == "Punjab"
    assert s.loc["UN10", "state"] == "Mizoram"
    assert s.loc["UN20", "state"] == "Haryana" and s.loc["UN20", "city"].startswith("Unknown")
    assert not s.loc["UN20", "location_known"] and np.isnan(s.loc["UN20", "latitude"])
    assert s.loc["UN30", "state"] == "Unassigned"
    assert s.loc["UN40", "state"] == "Unassigned" and s.loc["UN40", "state_source"] == "conflicting records"
    assert s.index.is_unique


def test_agency_name_in_a_real_state_keeps_state_and_location():
    raw = pd.DataFrame({
        "station_code": ["PB02", "MH07"], "city": ["PPCB", "PUNE"], "state_code": ["PB", "MH"],
        "latitude": [30.85, 18.76], "longitude": [75.85, 73.86], "elevation_m": 1, "topo_complexity": 0.1,
        "coastal_proximity": 0.0, "valley_factor": 0.1, "pin_code": 1, "id": [1, 2],
    })
    s = clean_stations(raw).set_index("station_code")
    assert s.loc["PB02", "state"] == "Punjab" and s.loc["PB02", "location_known"]
    assert s.loc["PB02", "city"].startswith("Unknown city")
    assert s.loc["MH07", "city"] == "Pune"
