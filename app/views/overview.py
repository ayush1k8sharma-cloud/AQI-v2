import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m
from core.aqi import CATEGORY_COLORS, CATEGORY_RANGES, CATEGORIES, category_of

df_all = data.daily()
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
with left.container(border=True):
    st.caption(f"Typical day in {last_year} · median AQI")
    if last["stations"]:
        st.metric("Median AQI", f"{last['median_aqi']:.0f}", label_visibility="collapsed")
        ui.aqi_badge(last["median_aqi"])
    else:
        st.metric("Median AQI", "—", label_visibility="collapsed")
    if len(panel) >= 2:
        change = panel["aqi"].iloc[-1] / panel["aqi"].iloc[0] - 1
        st.caption(f"Same {n_panel} stations, {int(panel['year'].iloc[0])}→{int(panel['year'].iloc[-1])}: "
                   f"**{change:+.0%}**. Comparing the same stations avoids the false improvement "
                   "caused by cleaner new stations joining.")

cols = right.columns(2)
ui.kpi(cols[0], "Stations", f"{k['stations']}", f"in {k['cities']} cities")
ui.kpi(cols[1], "Station-days scored", ui.fmt_int(k["station_days"]),
       "days with ≥16 hours of data and ≥3 pollutants")
cols = right.columns(2)
ui.kpi(cols[0], "Days Poor or worse", f"{k['poor_or_worse']:.1%}",
       f"about {round(k['poor_or_worse'] * 30)} days a month")
ui.kpi(cols[1], "Most common culprit", k["top_pollutant"],
       f"sets the AQI on {k['top_pollutant_share']:.0%} of days")

# map + categories ----------------------------------------------------------
c1, c2 = st.columns([3, 2])
with c1.container(border=True):
    st.subheader("Where it's worst")
    sm = m.station_means(df, data.stations())
    if len(sm):
        sm["category"] = sm["mean_aqi"].map(category_of)
        fig = px.scatter_map(sm, lat="latitude", lon="longitude", color="category",
                             color_discrete_map=CATEGORY_COLORS, category_orders={"category": CATEGORIES},
                             size=sm["days"].clip(upper=1500), size_max=14, zoom=3.4,
                             center={"lat": 22.5, "lon": 80}, map_style=ui.map_style(),
                             hover_name="city",
                             hover_data={"state": True, "station_code": True, "mean_aqi": ":.0f",
                                         "latitude": False, "longitude": False, "category": True})
        fig.update_layout(legend_title_text="")
        ui.chart(fig, 470)
        st.caption("Average AQI per station. Stations whose location is unknown are not shown.")
    else:
        st.info("No stations with a known location in this selection.")

with c2.container(border=True):
    st.subheader("How often each category happens")
    cs = m.category_shares(df)
    cs["range"] = CATEGORY_RANGES
    fig = px.bar(cs, x="share", y="category", orientation="h", color="category",
                 color_discrete_map=CATEGORY_COLORS, text=cs["share"].map("{:.1%}".format),
                 hover_data={"range": True, "share": ":.1%", "category": False})
    fig.update_layout(showlegend=False, yaxis=dict(categoryorder="array", categoryarray=CATEGORIES[::-1], title=""),
                      xaxis=dict(tickformat=".0%", title="Share of station-days", range=[0, cs["share"].max() * 1.22]))
    fig.update_traces(textposition="outside", cliponaxis=False)
    ui.chart(fig, 470)

# trend + pollutant ---------------------------------------------------------
c1, c2 = st.columns([3, 2])
with c1.container(border=True):
    st.subheader("Is it getting better?")
    yt = m.yearly_trend(df)
    fig = go.Figure()
    fig.add_scatter(x=yt["year"], y=yt["aqi"], name="All stations (network keeps growing)",
                    mode="lines+markers", line=dict(dash="dash", color="#9AA4B2"),
                    customdata=yt["stations"], hovertemplate="%{x}: %{y:.0f}<br>%{customdata} stations")
    if len(panel):
        fig.add_scatter(x=panel["year"], y=panel["aqi"], name=f"Same {n_panel} stations every year",
                        mode="lines+markers", line=dict(width=3, color=ui.ACCENT),
                        hovertemplate="%{x}: %{y:.0f}")
    fig.update_layout(yaxis_title="Average AQI", xaxis=dict(dtick=1))
    ui.chart(fig, 360)
    st.caption("Each station counts once per year. Trend lines only use station-years with at least "
               "120 scored days; the fixed set needs 200+ days in every year shown.")

with c2.container(border=True):
    st.subheader("What sets the AQI")
    ds = m.dominant_shares(df).head(5)
    fig = px.bar(ds, x="share", y="label", orientation="h", text=ds["share"].map("{:.0%}".format))
    fig.update_traces(marker_color=ui.ACCENT, textposition="outside", cliponaxis=False)
    fig.update_layout(yaxis=dict(autorange="reversed", title=""),
                      xaxis=dict(tickformat=".0%", title="Share of days it was the worst pollutant",
                                 range=[0, ds["share"].max() * 1.2]))
    ui.chart(fig, 360)

# findings ------------------------------------------------------------------
st.subheader("Key findings")
st.caption("Written from the data you have selected.")
f = m.findings(df)
if f:
    cols = st.columns(len(f))
    for col, (title, body) in zip(cols, f):
        with col:
            ui.insight(title, body)
ui.footer()
