import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m
from core.aqi import CATEGORY_COLORS, CATEGORY_RANGES, CATEGORIES, POLLUTANT_LABELS, category_of

df_all = data.daily()
stations = data.stations()
q = data.quality_summary()

ui.page_header(
    "India air quality · CPCB data 2009–2024",
    "How clean is India's air, really?",
    f"Daily readings from **{q['stations_with_data']} monitoring stations**, scored with the official "
    "CPCB method: every pollutant gets its own sub-index and the worst one sets the day's AQI. "
    "Days without enough data are left out, not guessed.",
)

years, state, season = ui.filter_bar(df_all)
df = m.filter_data(df_all, years, state, season)
k = m.kpis(df)
if k["stations"] == 0:
    ui.empty_note()
    st.stop()

# headline -------------------------------------------------------------------
last_year = years[1]
last = m.kpis(m.filter_data(df, (last_year, last_year)))
panel, n_panel = m.fixed_panel_trend(df, max(years[0], 2018), years[1])

left, right = st.columns([1.1, 2])
note = ""
if len(panel) >= 2:
    change = panel["aqi"].iloc[-1] / panel["aqi"].iloc[0] - 1
    note = (f"Same {n_panel} stations, {int(panel['year'].iloc[0])}→{int(panel['year'].iloc[-1])}: "
            f"**{change:+.0%}**. Comparing the same stations avoids the false improvement caused by "
            "cleaner new stations joining.")
if last["stations"]:
    cat = category_of(last["median_aqi"])
    ui.kpi(left, f"Typical day in {last_year} · median AQI", f"{last['median_aqi']:.0f}",
           f"**{cat}** · {note}", tone=ui.aqi_tone(last["median_aqi"]))
else:
    ui.kpi(left, f"Typical day in {last_year}", "—", note)

cols = right.columns(2)
ui.kpi(cols[0], "Stations", f"{k['stations']}", f"in {k['cities']} cities", tone="teal")
ui.kpi(cols[1], "Station-days scored", ui.fmt_int(k["station_days"]),
       "days with ≥16 hours of data and ≥3 pollutants", tone="violet")
cols = right.columns(2)
ui.kpi(cols[0], "Days Poor or worse", f"{k['poor_or_worse']:.1%}",
       f"about {round(k['poor_or_worse'] * 30)} days a month", tone="rose")
ui.kpi(cols[1], "Most common culprit", k["top_pollutant"],
       f"sets the AQI on {k['top_pollutant_share']:.0%} of days", tone="orange")

# map + categories ----------------------------------------------------------
c1, c2 = st.columns([3, 2])
picked_from_map = None
with ui.card(c1):
    st.subheader("Where it's worst")
    st.caption(":material/touch_app: **Click any dot** to open that station below.")
    sm = m.station_means(df, stations)
    if len(sm):
        sm["category"] = sm["mean_aqi"].map(category_of)
        fig = px.scatter_map(sm, lat="latitude", lon="longitude", color="category",
                             color_discrete_map=CATEGORY_COLORS, category_orders={"category": CATEGORIES},
                             size=sm["days"].clip(upper=1500), size_max=14, zoom=3.4,
                             center={"lat": 22.5, "lon": 80}, map_style=ui.map_style(),
                             hover_name="city", custom_data=["station_code"],
                             hover_data={"state": True, "station_code": True, "mean_aqi": ":.0f",
                                         "latitude": False, "longitude": False, "category": True})
        fig.update_layout(legend_title_text="", clickmode="event+select")
        event = st.plotly_chart(ui.style_fig(fig, 470), width="stretch", theme="streamlit",
                                config=ui.MAP_CONFIG, on_select="rerun",
                                selection_mode="points", key="ov_map")
        try:
            pts = event.selection.points
        except Exception:
            pts = []
        if pts and pts[0].get("customdata"):
            picked_from_map = str(pts[0]["customdata"][0])
    else:
        st.info("No stations with a known location in this selection.")

with ui.card(c2):
    st.subheader("How often each category happens")
    cs = m.category_shares(df)
    cs["range"] = CATEGORY_RANGES
    fig = px.bar(cs, x="share", y="category", orientation="h", color="category",
                 color_discrete_map=CATEGORY_COLORS, text=cs["share"].map("{:.1%}".format),
                 hover_data={"range": True, "share": ":.1%", "category": False})
    fig.update_layout(showlegend=False, yaxis=dict(categoryorder="array", categoryarray=CATEGORIES[::-1], title=""),
                      xaxis=dict(tickformat=".0%", title="Share of station-days", range=[0, cs["share"].max() * 1.22]))
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    ui.chart(fig, 470)

# station spotlight (from a map click or the picker) -------------------------
s_all = m.scored(df)
codes = sorted(set(s_all["station_code"].astype(str)))
meta = stations.set_index("station_code")


def label(c: str) -> str:
    return f"{meta.loc[c, 'city']}, {meta.loc[c, 'state']} ({c})" if c in meta.index else c


if picked_from_map and picked_from_map != st.session_state.get("_ov_last_click"):
    st.session_state["_ov_last_click"] = picked_from_map
    st.session_state["ov_station"] = picked_from_map
if "ov_station" in st.session_state and st.session_state["ov_station"] not in codes:
    del st.session_state["ov_station"]

with ui.card():
    h1, h2 = st.columns([2, 1.3])
    h1.subheader(":material/location_on: Station spotlight")
    picked = h2.selectbox("Station", codes, index=None, format_func=label, key="ov_station",
                          placeholder="Click a dot on the map, or search a station…",
                          label_visibility="collapsed")
    if picked is None:
        st.caption("Nothing selected yet. Click any dot on the map above, or search for a station.")
    else:
        one = s_all[s_all["station_code"].astype(str) == picked].sort_values("date")
        dom = one["dominant"].astype(str).value_counts()
        prof = m.monthly_profile(one).dropna()
        worst = prof.sort_values("aqi").iloc[-1] if len(prof) else None
        med = float(one["aqi"].median())
        cols = st.columns(4)
        ui.kpi(cols[0], "Median AQI", f"{med:.0f}", category_of(med) or "", tone=ui.aqi_tone(med))
        ui.kpi(cols[1], "Worst month", worst["month_name"] if worst is not None else "—",
               f"median AQI {worst['aqi']:.0f}" if worst is not None else "", tone="violet")
        ui.kpi(cols[2], "Days Poor or worse",
               f"{one['category'].isin(['Poor', 'Very Poor', 'Severe']).mean():.0%}",
               f"of {ui.fmt_int(len(one))} scored days", tone="rose")
        ui.kpi(cols[3], "Usual culprit", POLLUTANT_LABELS.get(dom.index[0], "—") if len(dom) else "—",
               f"{dom.iloc[0] / dom.sum():.0%} of days" if len(dom) else "", tone="orange")

        yrs = sorted(int(y) for y in one["year"].unique())
        a, b = st.columns([1.4, 2])
        with a:
            sy = one.groupby("year")["aqi"].mean().reset_index()
            sy["category"] = sy["aqi"].map(category_of)
            fig = px.bar(sy, x="year", y="aqi", color="category", color_discrete_map=CATEGORY_COLORS,
                         text=sy["aqi"].round(0), category_orders={"category": CATEGORIES},
                         labels={"aqi": "Average AQI", "year": "", "category": ""})
            fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
            fig.update_layout(xaxis=dict(dtick=1, type="category"), showlegend=False,
                              yaxis=dict(range=[0, sy["aqi"].max() * 1.2]),
                              title=dict(text="Average AQI, year by year", font_size=14))
            ui.chart(fig, 300)
        with b:
            if len(yrs) > 1:
                yr = st.select_slider("Calendar year", options=yrs, value=yrs[-1], key=f"ov_cal_{picked}")
            else:
                yr = yrs[0]
                st.caption(f"Calendar year: {yr}")
            ui.chart(ui.calendar_fig(one, yr), 230)
            ui.category_legend()

# trend + pollutant ---------------------------------------------------------
c1, c2 = st.columns([3, 2])
with ui.card(c1):
    st.subheader("Is it getting better?")
    yt = m.yearly_trend(df)
    fig = go.Figure()
    fig.add_scatter(x=yt["year"], y=yt["aqi"], name="All stations (network keeps growing)",
                    mode="lines+markers", line=dict(dash="dash", color="#9AA4B2"),
                    customdata=yt["stations"], hovertemplate="%{x}: %{y:.0f}<br>%{customdata} stations")
    if len(panel):
        fig.add_scatter(x=panel["year"], y=panel["aqi"], name=f"Same {n_panel} stations every year",
                        mode="lines+markers", line=dict(width=4, color=ui.ACCENT),
                        hovertemplate="%{x}: %{y:.0f}")
    fig.update_layout(yaxis_title="Average AQI", xaxis=dict(dtick=1))
    ui.chart(fig, 360)
    st.caption("Each station counts once per year. Trend lines only use station-years with at least "
               "120 scored days; the fixed set needs 200+ days in every year shown.")

with ui.card(c2):
    st.subheader("What sets the AQI")
    ds = m.dominant_shares(df).head(5)
    fig = px.bar(ds, x="share", y="label", orientation="h", text=ds["share"].map("{:.0%}".format),
                 color="label", color_discrete_sequence=["#14A3B5", "#8B6FE0", "#E07B39", "#3B82F6", "#2E9E5B"])
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(showlegend=False,
                      yaxis=dict(categoryorder="array", categoryarray=list(ds["label"])[::-1], title=""),
                      xaxis=dict(tickformat=".0%", title="Share of days it was the worst pollutant",
                                 range=[0, ds["share"].max() * 1.2]))
    ui.chart(fig, 360)

# findings ------------------------------------------------------------------
st.subheader("Key findings")
st.caption("Written from the data you have selected.")
f = m.findings(df)
if f:
    cols = st.columns(len(f))
    styles = [("violet", ":material/calendar_month:"), ("orange", ":material/factory:"),
              ("rose", ":material/warning:")]
    for col, (title, body), (tone, icon) in zip(cols, f, styles):
        with col:
            ui.insight(title, body, tone=tone, icon=icon)
ui.footer()
