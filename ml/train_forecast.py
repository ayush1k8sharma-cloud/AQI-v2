"""Train and evaluate the next-day AQI forecast.

Usage:  python -m ml.train_forecast

Split by time (never at random):
  train : target days up to 2022-12-31 (includes 2009-2014)
  tune  : 2023  (early stopping + prediction-interval width)
  test  : 2024  (touched once, at the end)
The final model is refit on train + tune with the tuned number of trees and
then scored on 2024.

Baselines it has to beat:
  persistence  : tomorrow's AQI = today's AQI
  climatology  : tomorrow's AQI = the station's median AQI for that month
                 (from training years)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.aqi import CATEGORIES, category  # noqa: E402
from ml.features import FEATURES, make_frame, station_typical  # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"
TRAIN_END, TUNE_YEAR, TEST_YEAR = 2022, 2023, 2024
PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=63,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=2)


def climatology(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    tr = train.assign(month=train["target_date"].dt.month)
    sm = tr.groupby(["station_code", "month"])["target"].median().rename("c1")
    m = tr.groupby("month")["target"].median().rename("c2")
    r = rows[["station_code", "target_month"]].rename(columns={"target_month": "month"})
    r = r.join(sm, on=["station_code", "month"]).join(m, on="month")
    return r["c1"].fillna(r["c2"]).to_numpy()


def scores(y, p) -> dict:
    yc, pc = category(y), category(p)
    idx = {c: i for i, c in enumerate(CATEGORIES)}
    yi, pi = yc.map(idx).to_numpy(), pc.map(idx).to_numpy()
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)),
        "category_accuracy": float(np.mean(yi == pi)),
        "within_one_category": float(np.mean(np.abs(yi - pi) <= 1)),
    }


def main() -> None:
    daily = pd.read_parquet(DATA / "aqi_daily.parquet")
    stations = pd.read_csv(DATA / "stations_clean.csv")
    f = make_frame(daily, stations)
    year = f["target_date"].dt.year
    train, tune, test = f[year <= TRAIN_END].copy(), f[year == TUNE_YEAR].copy(), f[year == TEST_YEAR].copy()

    # leakage guards
    assert train["target_date"].max() < tune["target_date"].min()
    assert tune["target_date"].max() < test["target_date"].min()
    assert (f["target_date"] > f["date"]).all()

    typ = station_typical(train.rename(columns={"target": "aqi"}))
    for part in (train, tune, test):
        part["station_typical_aqi"] = part["station_code"].map(typ)

    print(f"rows  train {len(train):,}  tune {len(tune):,}  test {len(test):,}")

    model = lgb.LGBMRegressor(n_estimators=3000, **PARAMS)
    model.fit(train[FEATURES], train["target"], eval_X=(tune[FEATURES],), eval_y=(tune["target"],),
              eval_metric="l1", callbacks=[lgb.early_stopping(150, verbose=False)])
    best_iter = int(model.best_iteration_ or 3000)
    tune_pred = model.predict(tune[FEATURES], num_iteration=best_iter)
    resid = tune["target"].to_numpy() - tune_pred
    interval = {"low": float(np.quantile(resid, 0.10)), "high": float(np.quantile(resid, 0.90))}
    tune_scores = scores(tune["target"], tune_pred)
    print(f"best iteration {best_iter}  tune MAE {tune_scores['mae']:.1f}")

    # refit on train + tune, evaluate once on test
    fit_all = pd.concat([train, tune])
    typ_all = station_typical(fit_all.rename(columns={"target": "aqi"}))
    fit_all["station_typical_aqi"] = fit_all["station_code"].map(typ_all)
    test["station_typical_aqi"] = test["station_code"].map(typ_all)
    final = lgb.LGBMRegressor(n_estimators=best_iter, **PARAMS)
    final.fit(fit_all[FEATURES], fit_all["target"])

    pred = np.clip(final.predict(test[FEATURES]), 0, 500)
    persist = test["aqi_today"].to_numpy()
    clim = climatology(fit_all, test)
    y = test["target"].to_numpy()

    results = {"model": scores(y, pred), "persistence": scores(y, persist),
               "climatology": scores(y, clim)}
    for name, r in results.items():
        print(f"{name:12s} MAE {r['mae']:6.1f}  RMSE {r['rmse']:6.1f}  R2 {r['r2']:.3f}  "
              f"category {r['category_accuracy']:.1%}")

    test_cat = category(y)
    by_season = pd.DataFrame({"season": test["target_date"].dt.month.map(
        {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer",
         6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon",
         11: "Post-monsoon"}), "model": np.abs(y - pred), "persistence": np.abs(y - persist)})
    season_mae = by_season.groupby("season")[["model", "persistence"]].mean().round(1)

    cm = confusion_matrix(test_cat, category(pred), labels=CATEGORIES)

    imp = pd.DataFrame({"feature": FEATURES,
                        "gain": final.booster_.feature_importance("gain")})
    imp["share"] = imp["gain"] / imp["gain"].sum()
    imp = imp.sort_values("share", ascending=False)

    # profile for the "Try it" form: station x month medians from fit years
    prof_src = daily[daily["year"] <= TUNE_YEAR]
    profile = (prof_src.groupby(["station_code", "month"], observed=True)
               [["pm25", "pm10", "no2", "so2", "co", "o3", "rh", "ws", "aqi"]].median().reset_index())
    profile["station_code"] = profile["station_code"].astype(str)

    MODELS.mkdir(exist_ok=True)
    final.booster_.save_model(str(MODELS / "forecast_lgbm.txt"))
    imp.to_csv(MODELS / "feature_importance.csv", index=False)
    profile.to_parquet(MODELS / "station_month_profile.parquet", index=False)
    pd.DataFrame({"station_code": typ_all.index.astype(str), "station_typical_aqi": typ_all.values}
                 ).to_csv(MODELS / "station_typical_aqi.csv", index=False)
    preds = pd.DataFrame({"station_code": test["station_code"].values,
                          "date": test["target_date"].values,
                          "actual": y.astype("float32"), "forecast": pred.astype("float32"),
                          "persistence": persist.astype("float32")})
    preds.to_parquet(MODELS / "forecast_test_predictions.parquet", index=False, compression="zstd")
    meta = {
        "features": FEATURES,
        "split": {"train": f"target days up to {TRAIN_END}", "tune": str(TUNE_YEAR),
                  "test": str(TEST_YEAR)},
        "rows": {"train": len(train), "tune": len(tune), "test": len(test)},
        "best_iteration": best_iter, "params": PARAMS,
        "tune_scores": tune_scores, "test_scores": results,
        "prediction_interval_80": interval,
        "season_mae": season_mae.to_dict(orient="index"),
        "confusion_matrix": {"labels": CATEGORIES, "matrix": cm.tolist()},
    }
    (MODELS / "forecast_meta.json").write_text(json.dumps(meta, indent=2))
    print(imp.head(8).to_string(index=False))
    print(season_mae)


if __name__ == "__main__":
    main()
