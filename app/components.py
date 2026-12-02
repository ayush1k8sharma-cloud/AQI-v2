"""Shared building blocks so every page looks the same.

Everything here uses Streamlit's own elements (metrics, bordered containers,
badges), so the light and dark themes from .streamlit/config.toml apply
automatically. No raw HTML is injected.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data
from core.aqi import CATEGORY_COLORS, category_of

ACCENT = "#14A3B5"
YEAR_MIN, YEAR_MAX = 2009, 2024
DEFAULT_YEARS = (2015, 2024)
SEASONS = ["All seasons", "Winter", "Summer", "Monsoon", "Post-monsoon"]
SEASON_HELP = "Winter: Dec–Feb · Summer: Mar–May · Monsoon: Jun–Sep · Post-monsoon: Oct–Nov"


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def map_style() -> str:
    return "carto-darkmatter" if is_dark() else "carto-positron"


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=36, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hoverlabel=dict(font_size=13))
    return fig


def chart(fig: go.Figure, height: int = 380) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch", theme="streamlit",
                    config={"displaylogo": False})


def page_header(kicker: str, title: str, intro: str) -> None:
    st.caption(kicker.upper())
    st.title(title)
    st.markdown(intro)


# ---------------------------------------------------------------- filters
def _keep(key: str) -> None:
    st.session_state[f"_{key}"] = st.session_state[key]


def _restore(key: str, default) -> None:
    # widget values are cleared when you switch pages; keep a copy and put it back
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"_{key}", default)


def filter_bar(df: pd.DataFrame, show_state: bool = True, show_season: bool = True,
               default_years: tuple[int, int] = DEFAULT_YEARS) -> tuple[tuple[int, int], str, str]:
    states = ["All India"] + sorted(s for s in df["state"].astype(str).unique() if s != "Unassigned")
    _restore("years", default_years)
    _restore("state", "All India")
    _restore("season", "All seasons")
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1.2, 1.2])
        years = c1.slider("Years", YEAR_MIN, YEAR_MAX, step=1, key="years",
                                 on_change=_keep, args=("years",),
                                 help="2009–2014 had very few stations (1–8), so the default starts at 2015.")
        state = c2.selectbox("State", states, key="state", on_change=_keep, args=("state",),
                             disabled=not show_state)
        season = c3.selectbox("Season", SEASONS, key="season", on_change=_keep, args=("season",),
                              help=SEASON_HELP, disabled=not show_season)
        st.caption("Every number and chart on this page updates with these filters.")
    if not show_state:
        state = "All India"
    if not show_season:
        season = "All seasons"
    return tuple(years), state, season


# ---------------------------------------------------------------- blocks
def kpi(col, label: str, value: str, note: str = "", help: str | None = None) -> None:
    with col.container(border=True):
        st.metric(label, value, help=help)
        if note:
            st.caption(note)


def insight(title: str, body: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(body)


def aqi_badge(value: float) -> None:
    cat = category_of(value)
    if cat is None:
        st.badge("No data", color="gray")
        return
    color = {"Good": "green", "Satisfactory": "green", "Moderate": "yellow", "Poor": "orange",
             "Very Poor": "red", "Severe": "red"}[cat]
    st.badge(cat, color=color)


def empty_note() -> None:
    st.info("No scored days match these filters. Try a wider year range or another state.")


def fmt_int(n: float) -> str:
    """Indian digit grouping: 7,54,118."""
    s = f"{int(round(n))}"
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def category_color_map() -> dict:
    return CATEGORY_COLORS


def footer() -> None:
    q = data.quality_summary()
    st.divider()
    st.caption(f"Data: Central Pollution Control Board (CPCB) monitoring stations, "
               f"{q['first_date'][:4]}–{q['last_date'][:4]} · AQI by the official CPCB method · "
               f"Built by Ayush Sharma, B.Tech CSE (AI/ML), DAVIET Jalandhar")
