import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m

df_all = data.daily()
ui.page_header("Punjab spotlight", "Punjab's air, season by season",
               "Home state of this project. Punjab's monitoring network is small, so every number "
               "here also shows how many stations and days it rests on.")

years, _, _ = ui.filter_bar(df_all, show_state=False, show_season=False)
india = m.filter_data(df_all, years)
pb = india[india["state"] == "Punjab"]
s = m.scored(pb)
if s.empty:
    ui.empty_note()
    st.stop()

k, ki = m.kpis(pb), m.kpis(india)
stub = s[s["month"].isin([10, 11])]
rest = s[~s["month"].isin([10, 11])]
cols = st.columns(4)
ui.kpi(cols[0], "Punjab median AQI", f"{k['median_aqi']:.0f}", f"India: {ki['median_aqi']:.0f}",
       tone=ui.aqi_tone(k["median_aqi"]))
ui.kpi(cols[1], "Stations", f"{k['stations']}", f"{ui.fmt_int(k['station_days'])} scored days", tone="teal")
ui.kpi(cols[2], "Oct–Nov median", f"{stub['aqi'].median():.0f}" if len(stub) else "—",
       f"rest of year: {rest['aqi'].median():.0f}" if len(rest) else "",
       tone=ui.aqi_tone(stub["aqi"].median()) if len(stub) else "orange")
ui.kpi(cols[3], "Days Poor or worse", f"{k['poor_or_worse']:.0%}", f"India: {ki['poor_or_worse']:.0%}",
       tone="rose")

c1, c2 = st.columns([3, 2])
with ui.card(c1):
    st.subheader("Punjab vs India, through the year")
    a = m.monthly_profile(pb).assign(where="Punjab")
    b = m.monthly_profile(india).assign(where="All India")
    fig = px.line(pd.concat([a, b]), x="month_name", y="aqi", color="where", markers=True,
                  color_discrete_map={"Punjab": ui.ACCENT, "All India": "#9AA4B2"},
                  labels={"aqi": "Median AQI", "month_name": "", "where": ""})
    fig.add_vrect(x0=8.5, x1=10.5, fillcolor="#E07B39", opacity=0.12, line_width=0,
                  annotation_text="stubble-burning season", annotation_position="top left")
    ui.chart(fig, 380)
with ui.card(c2):
    st.subheader("Cities")
    known = s[m.is_known_city(s["city"])]
    cr = (known.groupby("city", observed=True)
          .agg(median_aqi=("aqi", "median"), stations=("station_code", "nunique"), days=("aqi", "size"))
          .sort_values("median_aqi", ascending=False).reset_index())
    fig = px.bar(cr, x="median_aqi", y="city", orientation="h", text=cr["median_aqi"].round(0),
                 hover_data={"stations": True, "days": True}, labels={"median_aqi": "Median AQI", "city": ""})
    fig.update_traces(marker_color=ui.ACCENT)
    fig.update_layout(yaxis=dict(autorange="reversed"))
    ui.chart(fig, 380)

with ui.card():
    st.subheader("November, year by year")
    nov = s[s["month"] == 11].groupby("year").agg(aqi=("aqi", "median"), stations=("station_code", "nunique"),
                                                  days=("aqi", "size")).reset_index()
    fig = go.Figure(go.Bar(x=nov["year"], y=nov["aqi"], marker_color="#E07B39",
                           customdata=nov[["stations", "days"]],
                           hovertemplate="%{x}: %{y:.0f}<br>%{customdata[0]} stations, %{customdata[1]} days"))
    fig.update_layout(yaxis_title="Median AQI in November", xaxis=dict(dtick=1))
    ui.chart(fig, 320)
    st.caption("November is when crop-residue burning peaks. Compare years carefully: the number of "
               "Punjab stations changed over time (hover to see it).")
ui.footer()
