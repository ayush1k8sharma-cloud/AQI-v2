"""Shared building blocks so every page looks the same.

Everything uses Streamlit's own elements (metrics, containers, badges).
One small stylesheet (inject_style) gives keyed containers ("card-", "kpi-",
"insight-", "hero") a quiet, consistent card style that works in both themes.
Colour is reserved for meaning: the AQI category colours. No data is ever
written into HTML.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data
from core.aqi import CATEGORIES, CATEGORY_COLORS, category_of

ACCENT = "#14A3B5"
YEAR_MIN, YEAR_MAX = 2009, 2024
DEFAULT_YEARS = (2015, 2024)
SEASONS = ["All seasons", "Winter", "Summer", "Monsoon", "Post-monsoon"]
SEASON_HELP = "Winter: Dec–Feb · Summer: Mar–May · Monsoon: Jun–Sep · Post-monsoon: Oct–Nov"

_ids = itertools.count()


def inject_style() -> None:
    """A quiet, consistent look: neutral cards, one accent colour, AQI colours only where they mean something."""
    css = """
[class*="st-key-card-"],[class*="st-key-kpi-"],[class*="st-key-insight-"]{
 border:1px solid rgba(127,127,127,.24);border-radius:12px;background:rgba(127,127,127,.04);}
[class*="st-key-card-"]{padding:18px 20px 10px;}
[class*="st-key-kpi-"]{padding:14px 18px 8px;}
[class*="st-key-insight-"]{padding:16px 18px;height:100%;}
[class*="st-key-kpi-"] [data-testid="stMetricLabel"] p{text-transform:uppercase;letter-spacing:.06em;
 font-size:.74rem;font-weight:600;opacity:.75;}
[class*="st-key-kpi-"] [data-testid="stMetricValue"]{font-family:"Space Grotesk",sans-serif;font-weight:600;}
.st-key-hero [data-testid="stCaptionContainer"] p{color:#14A3B5;font-weight:600;letter-spacing:.08em;}
"""
    st.html("<style>" + css + "</style>")


def card(parent=None):
    """A rounded, softly shadowed card (use instead of container(border=True))."""
    return (parent or st).container(key=f"card-{next(_ids)}")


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


CHART_CONFIG = {"displaylogo": False, "displayModeBar": False}
MAP_CONFIG = {"displaylogo": False, "scrollZoom": False, "displayModeBar": False}  # page scroll never hijacked


def chart(fig: go.Figure, height: int = 380) -> None:
    is_map = any(t.type in ("scattermap", "scattermapbox") for t in fig.data)
    st.plotly_chart(style_fig(fig, height), width="stretch", theme="streamlit",
                    config=MAP_CONFIG if is_map else CHART_CONFIG)


def page_header(kicker: str, title: str, intro: str) -> None:
    with st.container(key="hero"):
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
    with card():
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
BADGE = {"Good": "green", "Satisfactory": "green", "Moderate": "yellow", "Poor": "orange",
         "Very Poor": "red", "Severe": "red"}


def kpi(col, label: str, value: str, note: str = "", help: str | None = None,
        tone: str = "neutral") -> None:
    """Neutral KPI card. A tone from aqi_tone() adds that AQI category's badge; other tones are ignored."""
    with col.container(key=f"kpi-{next(_ids)}"):
        st.metric(label, value, help=help)
        if tone.startswith("aqi:"):
            cat = tone[4:]
            st.markdown(f":{BADGE[cat]}-badge[{cat}]")
        if note:
            st.caption(note)


def aqi_tone(value: float) -> str:
    cat = category_of(value) if value is not None and not pd.isna(value) else None
    return f"aqi:{cat}" if cat else "neutral"


def insight(title: str, body: str, tone: str = "", icon: str = ":material/insights:") -> None:
    """A neutral note card. `tone` is accepted for compatibility and not used."""
    with st.container(key=f"insight-{next(_ids)}"):
        st.markdown(f"{icon} **{title}**")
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


def calendar_fig(one: pd.DataFrame, year: int) -> go.Figure:
    """GitHub-style calendar: one square per day, coloured by its AQI category."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    a = one.set_index("date")["aqi"].reindex(days)
    start = days[0] - pd.Timedelta(days=days[0].dayofweek)  # Monday of week 1
    week = ((days - start).days // 7).to_numpy()
    dow = days.dayofweek.to_numpy()
    cat_idx = pd.Series(category_of(v) if pd.notna(v) else None for v in a.values).map(
        {c: i for i, c in enumerate(CATEGORIES)}).to_numpy(dtype="float")
    z = np.full((7, week.max() + 1), np.nan)
    text = np.full((7, week.max() + 1), "", dtype=object)
    z[dow, week] = cat_idx
    for d, w, day, v in zip(dow, week, days, a.values):
        text[d, w] = f"{day:%a %d %b %Y}<br>" + (f"AQI {v:.0f} · {category_of(v)}" if pd.notna(v) else "no data")
    n = len(CATEGORIES)
    scale = []
    for i, c in enumerate(CATEGORIES):
        scale += [[i / n, CATEGORY_COLORS[c]], [(i + 1) / n, CATEGORY_COLORS[c]]]
    fig = go.Figure(go.Heatmap(z=z, text=text, hoverinfo="text", colorscale=scale, zmin=-0.5, zmax=n - 0.5,
                               xgap=3, ygap=3, showscale=False))
    months = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
    fig.update_layout(
        yaxis=dict(tickvals=list(range(7)), ticktext=["Mon", "", "Wed", "", "Fri", "", "Sun"],
                   autorange="reversed", showgrid=False, zeroline=False),
        xaxis=dict(tickvals=[(m - start).days // 7 for m in months], ticktext=[f"{m:%b}" for m in months],
                   showgrid=False, zeroline=False, side="top"),
        plot_bgcolor="rgba(127,127,127,0.10)")
    return fig


def coverage_chart(cov: pd.DataFrame, height: int = 280) -> None:
    """Stations per year; years with few stations shown in grey and labelled in plain words."""
    from core.metrics import LIMITED_DATA_STATIONS
    d = cov.assign(coverage=cov["limited_data"].map(
        {True: f"Limited data (fewer than {LIMITED_DATA_STATIONS} stations)", False: "Enough stations"}))
    fig = go.Figure()
    for label, color in [("Enough stations", ACCENT),
                         (f"Limited data (fewer than {LIMITED_DATA_STATIONS} stations)", "#9AA4B2")]:
        part = d[d["coverage"] == label]
        if len(part):
            fig.add_bar(x=part["year"], y=part["stations"], name=label, marker_color=color,
                        hovertemplate="%{x}: %{y} stations<extra></extra>")
    fig.update_layout(xaxis=dict(dtick=1), yaxis_title="Stations reporting", barmode="overlay")
    chart(fig, height)


def category_legend() -> None:
    st.markdown("  ".join(f":{c}-badge[{cat}]" for cat, c in zip(
        CATEGORIES, ["green", "green", "yellow", "orange", "red", "red"])))


def category_color_map() -> dict:
    return CATEGORY_COLORS


def footer() -> None:
    q = data.quality_summary()
    st.divider()
    st.caption(f"Data: Central Pollution Control Board (CPCB) monitoring stations, "
               f"{q['first_date'][:4]}–{q['last_date'][:4]} · AQI by the official CPCB method · "
               f"Built by Ayush Sharma, B.Tech CSE (AI/ML), DAVIET Jalandhar")
