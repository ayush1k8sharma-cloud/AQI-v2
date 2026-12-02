"""Cached loading of the prepared files (all produced offline by the pipeline/ml scripts)."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"


@st.cache_data(show_spinner="Loading air-quality data…")
def daily() -> pd.DataFrame:
    return pd.read_parquet(DATA / "aqi_daily.parquet")


@st.cache_data
def stations() -> pd.DataFrame:
    s = pd.read_csv(DATA / "stations_clean.csv")
    s["station_code"] = s["station_code"].astype(str)
    return s


@st.cache_data
def quality_summary() -> dict:
    return json.loads((DATA / "quality_summary.json").read_text())


@st.cache_data
def quality_by_station() -> pd.DataFrame:
    return pd.read_csv(DATA / "quality_by_station.csv")


@st.cache_data
def forecast_meta() -> dict:
    return json.loads((MODELS / "forecast_meta.json").read_text())


@st.cache_data
def forecast_predictions() -> pd.DataFrame:
    return pd.read_parquet(MODELS / "forecast_test_predictions.parquet")


@st.cache_data
def feature_importance() -> pd.DataFrame:
    return pd.read_csv(MODELS / "feature_importance.csv")


@st.cache_data
def station_profile() -> pd.DataFrame:
    p = pd.read_parquet(MODELS / "station_month_profile.parquet")
    p["station_code"] = p["station_code"].astype(str)
    return p


@st.cache_data
def station_typical() -> pd.Series:
    t = pd.read_csv(MODELS / "station_typical_aqi.csv")
    return t.set_index(t["station_code"].astype(str))["station_typical_aqi"]


@st.cache_resource
def forecast_model() -> lgb.Booster:
    return lgb.Booster(model_file=str(MODELS / "forecast_lgbm.txt"))


@st.cache_data
def clusters() -> pd.DataFrame:
    return pd.read_csv(MODELS / "station_clusters.csv")


@st.cache_data
def cluster_profiles() -> pd.DataFrame:
    return pd.read_csv(MODELS / "cluster_profiles.csv")


@st.cache_data
def cluster_meta() -> dict:
    return json.loads((MODELS / "cluster_meta.json").read_text())
