import plotly.express as px
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m
from core.aqi import POLLUTANT_LABELS, POLLUTANTS

df_all = data.daily()
ui.page_header("Pollutants", "Which pollutant drives the AQI?",
               "The CPCB AQI is the worst of seven sub-indices. Here is which one wins, when, "
               "and how often each pollutant breaks India's own safety limits (NAAQS).")

years, state, season = ui.filter_bar(df_all)
df = m.filter_data(df_all, years, state, season)
if m.scored(df).empty:
    ui.empty_note()
    st.stop()

c1, c2 = st.columns(2)
with c1.container(border=True):
    st.subheader("Worst pollutant, by season")
    t = m.dominant_by_season(df)
    long = t.reset_index().melt(id_vars="season", var_name="pollutant", value_name="share")
    long["pollutant"] = long["pollutant"].map(POLLUTANT_LABELS)
    fig = px.bar(long, x="season", y="share", color="pollutant", text=long["share"].map(lambda v: f"{v:.0%}" if v >= 0.06 else ""),
                 labels={"share": "Share of days", "season": "", "pollutant": ""})
    fig.update_layout(yaxis=dict(tickformat=".0%"), barmode="stack")
    ui.chart(fig, 400)
    st.caption("PM2.5 (smoke, combustion) tends to win in winter; PM10 (dust) in the dry summer.")

with c2.container(border=True):
    st.subheader("Days above the national limit")
    ex = m.exceedance(df)
    fig = px.bar(ex, x="share_above", y="pollutant", orientation="h",
                 text=ex["share_above"].map("{:.0%}".format),
                 hover_data={"limit": True, "days_measured": True},
                 labels={"share_above": "Share of measured days above the NAAQS limit", "pollutant": ""})
    fig.update_traces(marker_color=ui.ACCENT, textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis=dict(tickformat=".0%", range=[0, max(ex["share_above"].max() * 1.2, 0.05)]),
                  yaxis=dict(autorange="reversed"))
    ui.chart(fig, 400)
    st.caption("Limits: PM2.5 60, PM10 100, NO₂ 80, SO₂ 80, ozone 100 (8-h), NH₃ 400 µg/m³; CO 2 mg/m³ (8-h).")

c1, c2 = st.columns(2)
with c1.container(border=True):
    st.subheader("Levels through the year")
    pick = st.selectbox("Pollutant", POLLUTANTS, format_func=POLLUTANT_LABELS.get, key="pol_pick")
    prof = df.groupby("month")[pick].median().reindex(range(1, 13)).reset_index()
    prof["month_name"] = m.MONTH_NAMES
    unit = "mg/m³" if pick == "co" else "µg/m³"
    fig = px.line(prof, x="month_name", y=pick, markers=True, labels={pick: f"Median ({unit})", "month_name": ""})
    fig.update_traces(line=dict(color=ui.ACCENT, width=3))
    fig.add_hline(y=m.NAAQS[pick], line_dash="dot", annotation_text="NAAQS limit", line_color="#D3362D")
    ui.chart(fig, 360)

with c2.container(border=True):
    st.subheader("How pollutants move together")
    sample = df[POLLUTANTS].dropna(how="all").sample(min(len(df), 100000), random_state=2)
    corr = sample.corr(method="spearman", min_periods=500)
    labels = [POLLUTANT_LABELS[p] for p in corr.columns]
    fig = px.imshow(corr, x=labels, y=labels, zmin=-1, zmax=1, text_auto=".2f",
                    color_continuous_scale="RdBu_r", aspect="auto")
    ui.chart(fig, 360)
    st.caption("Spearman correlation of daily values, using only real measurements (nothing filled "
               "in). PM2.5 and PM10 rise and fall together; ozone behaves differently.")
ui.footer()
