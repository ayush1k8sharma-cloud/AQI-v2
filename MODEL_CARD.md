# Model card: next-day AQI forecast

**What it does:** predicts a monitoring station's CPCB AQI for tomorrow.

**Model:** LightGBM regressor with an absolute-error objective, learning rate 0.03 and 63 leaves.
159 trees, chosen by early stopping on 2023. See `ml/train_forecast.py`.

## Inputs (25)

All inputs are known by the end of *today*:
- AQI today, yesterday and 2 days ago; 3-day and 7-day averages; the change since yesterday.
- Today's PM2.5, PM10, NO₂, SO₂, CO and ozone; today's humidity and wind speed.
- The target day's month, day of week and time of year (sine/cosine).
- The station's typical AQI. This is computed from the training years only.
- The station's location and terrain: latitude, longitude, elevation, coastal proximity, valley factor
  and terrain complexity. These are missing for stations whose location is unknown, and LightGBM
  handles the gaps.

Lags are taken on a continuous calendar. If a station skipped a day, "yesterday" is missing rather
than borrowed from an older day.

## Data and split

| Part | Target days | Rows | Used for |
|---|---|---|---|
| Train | 2009 – 2022 | 372,665 | fitting |
| Tune | 2023 | 135,509 | early stopping, error bands |
| Test | 2024 | 155,468 | final score, used once |

After tuning, the model was refit on 2009–2023 with the chosen number of trees, then scored on 2024.
The split is by time, never at random. The tests in `tests/test_features_and_models.py` check
for leakage.

## Results on 2024

| | MAE | RMSE | R² | Right category | Within one category |
|---|---|---|---|---|---|
| **LightGBM** | **21.6** | **35.2** | **0.817** | **72.7%** | **98.8%** |
| Tomorrow = today | 22.8 | 38.3 | 0.783 | 71.9% | 98.2% |
| Station's monthly median | 40.9 | 59.6 | 0.474 | 52.9% | 93.4% |

Error by season (MAE, model vs "tomorrow = today"):

| Season | Model | Tomorrow = today |
|---|---|---|
| Monsoon | 14.4 | 15.3 |
| Summer | 20.8 | 22.6 |
| Post-monsoon | 25.9 | 27.2 |
| Winter | 28.2 | 29.4 |

The 80% error band (from 2023 residuals) runs from about −32 to +38 AQI points around the forecast.

## Why the gain over "tomorrow = today" is small

Air quality is very persistent from one day to the next. The large changes come from weather: wind,
rain, temperature inversions and dust storms. This dataset doesn't include weather forecasts, so no
model can foresee those changes. Five other setups were tried on the tuning year (L2, Huber, predicting
the change instead of the level, and others). All of them landed within about 1 AQI point of each other.
The most important input, by far, is today's AQI.

## Clustering (`ml/clusters.py`)

- **Method:** K-Means on 13 features per station: the log of its mean AQI, plus 12 monthly values
  divided by that mean (the shape of its year).
- **Stations:** 499 stations with ≥365 scored days from 2015 onwards and data in all 12 months.
- **Choosing k:** silhouette scores for k = 3–7 are close (≈0.19). The best is k = 4, so the groups are a
  useful summary rather than sharp boundaries.

## Intended use and limits

- **Intended use:** an educational project demonstrating time-aware evaluation and honest baselines.
- **Not for:** health advice, alerts or policy.
- **Weaker for some stations:** those with short histories, unknown locations, or a sudden change in
  equipment.
