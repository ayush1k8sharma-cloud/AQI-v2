"""Cached loading of the prepared files (all produced offline by the pipeline/ml scripts)."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"


def _mtime(path: Path) -> float:
    """Cache key: a rebuilt file gets a new timestamp, so stale cached data is never served."""
    return path.stat().st_mtime


@st.cache_data(show_spinner="Loading air-quality data…")
def _daily(version: float) -> pd.DataFrame:
    return pd.read_parquet(DATA / "aqi_daily.parquet")


def daily() -> pd.DataFrame:
    return _daily(_mtime(DATA / "aqi_daily.parquet"))


@st.cache_data
def _stations(version: float) -> pd.DataFrame:
    s = pd.read_csv(DATA / "stations_clean.csv")
    s["station_code"] = s["station_code"].astype(str)
    return s


def stations() -> pd.DataFrame:
    return _stations(_mtime(DATA / "stations_clean.csv"))


@st.cache_data
def _quality_summary(version: float) -> dict:
    return json.loads((DATA / "quality_summary.json").read_text())


def quality_summary() -> dict:
    return _quality_summary(_mtime(DATA / "quality_summary.json"))


@st.cache_data
def _quality_by_station(version: float) -> pd.DataFrame:
    return pd.read_csv(DATA / "quality_by_station.csv")


def quality_by_station() -> pd.DataFrame:
    return _quality_by_station(_mtime(DATA / "quality_by_station.csv"))


@st.cache_data
def _forecast_meta(version: float) -> dict:
    return json.loads((MODELS / "forecast_meta.json").read_text())


def forecast_meta() -> dict:
    return _forecast_meta(_mtime(MODELS / "forecast_meta.json"))


@st.cache_data
def _forecast_predictions(version: float) -> pd.DataFrame:
    return pd.read_parquet(MODELS / "forecast_test_predictions.parquet")


def forecast_predictions() -> pd.DataFrame:
    return _forecast_predictions(_mtime(MODELS / "forecast_test_predictions.parquet"))


@st.cache_data
def _feature_importance(version: float) -> pd.DataFrame:
    return pd.read_csv(MODELS / "feature_importance.csv")


def feature_importance() -> pd.DataFrame:
    return _feature_importance(_mtime(MODELS / "feature_importance.csv"))


@st.cache_data
def _station_profile(version: float) -> pd.DataFrame:
    p = pd.read_parquet(MODELS / "station_month_profile.parquet")
    p["station_code"] = p["station_code"].astype(str)
    return p


def station_profile() -> pd.DataFrame:
    return _station_profile(_mtime(MODELS / "station_month_profile.parquet"))


@st.cache_data
def _station_typical(version: float) -> pd.Series:
    t = pd.read_csv(MODELS / "station_typical_aqi.csv")
    return t.set_index(t["station_code"].astype(str))["station_typical_aqi"]


def station_typical() -> pd.Series:
    return _station_typical(_mtime(MODELS / "station_typical_aqi.csv"))


@st.cache_resource
def _forecast_model(version: float) -> lgb.Booster:
    return lgb.Booster(model_file=str(MODELS / "forecast_lgbm.txt"))


def forecast_model() -> lgb.Booster:
    return _forecast_model(_mtime(MODELS / "forecast_lgbm.txt"))


@st.cache_data
def _clusters(version: float) -> pd.DataFrame:
    return pd.read_csv(MODELS / "station_clusters.csv")


def clusters() -> pd.DataFrame:
    return _clusters(_mtime(MODELS / "station_clusters.csv"))


@st.cache_data
def _cluster_profiles(version: float) -> pd.DataFrame:
    return pd.read_csv(MODELS / "cluster_profiles.csv")


def cluster_profiles() -> pd.DataFrame:
    return _cluster_profiles(_mtime(MODELS / "cluster_profiles.csv"))


@st.cache_data
def _cluster_meta(version: float) -> dict:
    return json.loads((MODELS / "cluster_meta.json").read_text())


def cluster_meta() -> dict:
    return _cluster_meta(_mtime(MODELS / "cluster_meta.json"))
