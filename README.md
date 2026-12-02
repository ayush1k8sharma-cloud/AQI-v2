# AQI India v2: air quality across India, 2009–2024

An interactive dashboard and machine-learning study of India's air quality, built from
**7.2 crore raw 15-minute readings** from **546 CPCB monitoring stations**.

*B.Tech Computer Science & Engineering (AI/ML) project, DAVIET Jalandhar, by Ayush Sharma.*

**Live app:** https://airindia.streamlit.app

---

## What's new in version 2

Version 1 had a few problems. They changed what the dashboard concluded, so v2 rebuilds the project from scratch:

| Problem in v1 | Fix in v2 |
|---|---|
| Missing PM2.5 values (≈14.5% of rows) were filled with one national median and then treated as real | Nothing is filled in. A pollutant counts for a day only with **≥16 valid hours** (CPCB rule) |
| US EPA AQI formula, labelled with Indian category names | **Official CPCB AQI**: 7 pollutant sub-indices, the worst one wins, capped at 500 |
| PM2.5 only | PM2.5, PM10, NO₂, SO₂, CO, O₃ and NH₃ (CO and O₃ as 8-hour maxima) |
| "Air got cleaner every year" was mostly cleaner new stations joining | Trends also shown on a **fixed set of stations** reporting every year |
| 106 stations under "Unknown" state; pollution-board names ("PCBA", "PPCB") ranked as cities | States recovered from city names and pollution-board names; board names are never ranked as cities |
| Hard-coded numbers and insight text | Every number is calculated from the filtered data |
| No sensor checks | Negative, stuck, ceiling and impossible (PM2.5 > PM10) readings removed and counted |
| 2 GB of raw CSVs in the repo | Only the 25 MB processed file is committed |

## Key findings (2015–2024)

- A typical station-day has an AQI of **106 (Moderate)**. **20%** of station-days are *Poor* or worse.
- The **same 92 stations** went from an average AQI of **180 in 2018 to 153 in 2024** (−15%), with a COVID
  dip in 2020. Averaging *all* stations shows a much bigger drop (173 → 117), because most new stations are in cleaner places.
- **November** is the worst month: its median AQI is **2.6×** July's.
- **PM2.5 sets the AQI on 54% of winter days. In summer, PM10 (dust) leads on 51% of days.**
- **Delhi** has the highest median AQI (181). Mizoram, Meghalaya and Arunachal Pradesh are the cleanest (32–48).

## Machine learning

**1. Next-day AQI forecast (supervised, LightGBM).** It predicts tomorrow's AQI for a station from the last
week of readings, the calendar and the station's location. The data is split **by time**: train ≤2022,
tune 2023, test 2024. The model is compared against two simple baselines:

| On 2024 (155,468 station-days) | Mean abs. error | R² | Right category |
|---|---|---|---|
| **LightGBM** | **21.6** | **0.817** | **72.7%** |
| Tomorrow = today | 22.8 | 0.783 | 71.9% |
| Station's monthly median | 40.9 | 0.474 | 52.9% |

The model is only about 5% better than "tomorrow = today". That's honest: day-to-day changes depend mostly
on weather, and this dataset has no weather forecasts. See [`MODEL_CARD.md`](MODEL_CARD.md).

**2. Station "pollution personalities" (unsupervised, K-Means).** 499 stations are grouped by the level
and the shape of their year (12 monthly medians); k = 4 is chosen by silhouette score. The four groups:
*Clean and steady* (mostly the south and the coast), *Moderate with a winter rise*, *Sharp winter peak*
(Bihar, West Bengal), and *High all year, worst in winter* (Delhi, UP, Haryana).

## The app (8 pages)

Overview · Trends · Explore (state → city → station) · Pollutants · Punjab Spotlight ·
**Forecast & Patterns** (machine learning) · Methodology & data quality · About/FAQ.
It has light and dark themes (menu ⋮ → Settings), shared filters for years, state and season, a clickable
map that opens any station in a spotlight panel, and a calendar heatmap showing every day's AQI category.

## Project structure

```
streamlit_app.py          entry point (top navigation)
app/views/                the 8 pages
app/components.py         shared filters, KPI tiles, cards, chart styling
app/data.py               cached loading of data and models
core/aqi.py               CPCB breakpoints, sub-index, AQI, categories
core/metrics.py           every number shown in the app
pipeline/build_dataset.py raw 15-min CSVs -> daily CPCB AQI (sensor checks, 16-hour rule)
pipeline/stations.py      station metadata fixes (states, placeholder coordinates)
ml/features.py            leakage-safe forecast features
ml/train_forecast.py      LightGBM + baselines + evaluation
ml/clusters.py            K-Means station clustering
data/                     aqi_daily.parquet (25 MB) + quality reports
models/                   trained model, predictions, clusters, metrics
tests/                    105 automated tests
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Rebuild everything from raw data

The raw data (≈8 GB, one CSV of 15-minute readings per station, in state folders, plus `stations.csv`)
comes from a public Kaggle dataset by *omsandeeppatil* of CPCB station data. Download it, then:

```bash
pip install -r requirements-dev.txt
python -m pipeline.build_dataset --raw /path/to/raw   # ~2-3 min, writes data/
python -m ml.train_forecast                           # ~20 s, writes models/
python -m ml.clusters                                 # writes models/
pytest                                                # 105 tests
```

## Tests

`pytest` runs 105 checks:
- **AQI formula**: CPCB breakpoints, the 3-pollutant rule, category boundaries
- **Pipeline**: tested on synthetic stations with known answers (16-hour rule, 8-hour ozone, sensor checks, no filling)
- **Station fixes**
- **ML features**: no data leakage (lags follow the calendar, the target is always the next day)
- **Dataset integrity**
- **The app**: every page is run headlessly under 5 different filter settings, plus navigation,
  the forecast form and the station drill-down

## Deploy on Streamlit Community Cloud

1. Go to share.streamlit.io → **Create app** → choose this repo, branch `main`, main file `streamlit_app.py`.
2. In **Advanced settings**, choose **Python 3.13**.
3. Deploy. `requirements.txt` and `packages.txt` are picked up automatically.

## Limitations

- **Missing locations:** 78 stations have no usable location in the source data. They count in
  national and state figures, but they're not shown on the maps.
- **Few early stations:** 2009–2014 had only 1–8 stations. These years are marked as limited data.
- **Station AQI, not population exposure:** the station network isn't evenly spread across India, so
  the AQI is an average over stations, not over people.
- **No weather in the forecast:** the forecast has no weather inputs, so treat it as a study model,
  not a health warning service.
