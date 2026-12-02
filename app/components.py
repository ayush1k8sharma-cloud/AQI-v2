"""Shared building blocks so every page looks the same.

Everything uses Streamlit's own elements (metrics, containers, badges).
One small stylesheet (inject_style) adds colour: it only targets containers
we gave a key ("card-", "kpi-", "insight-", "hero"), and uses translucent
colours so it looks right in both the light and dark themes. No data is
ever written into HTML.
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

# tone -> (fill colour, readable text colour in both themes)
TONES = {
    "teal": ("#14A3B5", "#14A3B5"), "violet": ("#8B6FE0", "#8B6FE0"), "orange": ("#E07B39", "#E07B39"),
    "blue": ("#3B82F6", "#3B82F6"), "rose": ("#E0533F", "#E0533F"), "green": ("#2E9E5B", "#2E9E5B"),
    "lime": ("#8DBF3F", "#5E9A1F"), "amber": ("#E5B92E", "#B8860B"), "maroon": ("#8E1B1B", "#C0392B"),
}
CATEGORY_TONE = {"Good": "green", "Satisfactory": "lime", "Moderate": "amber", "Poor": "orange",
                 "Very Poor": "rose", "Severe": "maroon"}
_ids = itertools.count()


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def inject_style() -> None:
    """Colourful cards, hero banner and buttons (theme-safe, translucent colours)."""
    tones = []
    for name, (fill, text) in TONES.items():
        tones.append(
            f'[class*="st-key-kpi-{name}-"]{{background:linear-gradient(135deg,{_rgba(fill, .24)},{_rgba(fill, .05)});'
            f'border:1px solid {_rgba(fill, .45)};border-top:4px solid {fill};}}'
            f'[class*="st-key-kpi-{name}-"] [data-testid="stMetricValue"]{{color:{text};}}'
            f'[class*="st-key-insight-{name}-"]{{background:linear-gradient(135deg,{_rgba(fill, .18)},{_rgba(fill, .03)});'
            f'border:1px solid {_rgba(fill, .35)};}}')
    css = """
.stApp{background-image:radial-gradient(900px 480px at 0% -8%,rgba(20,163,181,.13),transparent 60%),
 radial-gradient(800px 460px at 100% -6%,rgba(139,111,224,.12),transparent 60%);}
[class*="st-key-card-"]{background:linear-gradient(180deg,rgba(127,127,127,.07),rgba(127,127,127,.02));
 border:1px solid rgba(127,127,127,.22);border-radius:18px;padding:18px 20px 12px;
 box-shadow:0 1px 2px rgba(0,0,0,.06),0 10px 28px rgba(0,0,0,.07);transition:box-shadow .2s,transform .2s;}
[class*="st-key-card-"]:hover{box-shadow:0 2px 4px rgba(0,0,0,.08),0 16px 36px rgba(0,0,0,.13);}
[class*="st-key-kpi-"]{border-radius:16px;padding:14px 18px 10px;transition:transform .18s,box-shadow .18s;}
[class*="st-key-kpi-"]:hover{transform:translateY(-3px);box-shadow:0 12px 28px rgba(0,0,0,.16);}
[class*="st-key-kpi-"] [data-testid="stMetricLabel"] p{text-transform:uppercase;letter-spacing:.05em;
 font-size:.78rem;font-weight:600;opacity:.85;}
[class*="st-key-kpi-"] [data-testid="stMetricValue"]{font-family:"Space Grotesk",sans-serif;font-weight:700;}
[class*="st-key-insight-"]{border-radius:16px;padding:16px 18px;height:100%;transition:transform .18s;}
[class*="st-key-insight-"]:hover{transform:translateY(-2px);}
.st-key-hero{border-radius:24px;padding:26px 30px 20px;margin-bottom:6px;
 background:linear-gradient(120deg,rgba(20,163,181,.20),rgba(139,111,224,.16) 55%,rgba(224,123,57,.12));
 border:1px solid rgba(127,127,127,.20);}
.st-key-hero h1{background:linear-gradient(90deg,#14A3B5,#8B6FE0 60%,#E07B39);-webkit-background-clip:text;
 background-clip:text;color:transparent !important;}
[data-testid^="stBaseButton-primary"]{background:linear-gradient(90deg,#14A3B5,#8B6FE0) !important;
 border:0 !important;color:#fff !important;font-weight:600;}
[data-testid^="stBaseButton-primary"]:hover{filter:brightness(1.08);}
"""
    st.html("<style>" + css + "".join(tones) + "</style>")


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
MAP_CONFIG = {"displaylogo": False, "scrollZoom": False}  # page scroll never hijacked by the map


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
def kpi(col, label: str, value: str, note: str = "", help: str | None = None,
        tone: str = "teal") -> None:
    with col.container(key=f"kpi-{tone}-{next(_ids)}"):
        st.metric(label, value, help=help)
        if note:
            st.caption(note)


def aqi_tone(value: float) -> str:
    cat = category_of(value) if value is not None and not pd.isna(value) else None
    return CATEGORY_TONE.get(cat, "teal")


def insight(title: str, body: str, tone: str = "teal", icon: str = ":material/insights:") -> None:
    with st.container(key=f"insight-{tone}-{next(_ids)}"):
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
