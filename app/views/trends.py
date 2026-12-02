import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m

df_all = data.daily()
ui.page_header("Trends", "How AQI changes over time",
               "Across the years, and through the year. Years with fewer than "
               f"{m.LIMITED_DATA_STATIONS} stations are shaded as limited data.")

years, state, season = ui.filter_bar(df_all)
df = m.filter_data(df_all, years, state, season)
if m.scored(df).empty:
    ui.empty_note()
    st.stop()

tab_years, tab_months, tab_grid = st.tabs(["Over the years", "Through the year", "Year × month"])

with tab_years:
    yt = m.yearly_trend(df)
    c1, c2 = st.columns([3, 1])
    with ui.card(c1):
        fig = go.Figure()
        for _, r in yt[yt["limited_data"]].iterrows():
            fig.add_vrect(x0=r["year"] - 0.5, x1=r["year"] + 0.5, fillcolor="#9AA4B2", opacity=0.15, line_width=0)
        fig.add_scatter(x=yt["year"], y=yt["aqi"], mode="lines+markers", name="All stations",
                        line=dict(color="#9AA4B2", dash="dash"), customdata=yt["stations"],
                        hovertemplate="%{x}: %{y:.0f} (%{customdata} stations)")
        panel, n = None, 0
        if years[1] >= 2017:
            start = st.slider("Fixed station set starts in", 2015, years[1] - 1,
                              value=min(2018, years[1] - 1), key="panel_start")
            panel, n = m.fixed_panel_trend(df, start, years[1])
        else:
            st.caption("Pick an end year of 2017 or later to see the fixed-station line.")
        if panel is not None and len(panel):
            fig.add_scatter(x=panel["year"], y=panel["aqi"], mode="lines+markers",
                            name=f"Same {n} stations every year", line=dict(color=ui.ACCENT, width=3))
        fig.update_layout(yaxis_title="Average AQI", xaxis=dict(dtick=1))
        ui.chart(fig, 420)
    with c2:
        ui.insight("Why two lines?", tone="violet", icon=":material/help:", body=
                   "The network grew from a handful of stations to over 500, and many new ones are in "
                   "cleaner places. The dashed line mixes *the air changing* with *who is measuring*. "
                   "The solid line follows the **same stations** every year, so only the air changes.")
        if panel is not None and len(panel) >= 2:
            ch = panel["aqi"].iloc[-1] / panel["aqi"].iloc[0] - 1
            ui.insight("Fixed-station change", tone="teal", icon=":material/trending_down:", body=
                       f"{int(panel['year'].iloc[0])}→{int(panel['year'].iloc[-1])}: **{ch:+.0%}** "
                       f"across {n} stations.")
    with ui.card():
        st.markdown("**Stations reporting each year**")
        fig = px.bar(yt, x="year", y="stations", color="limited_data",
                     color_discrete_map={True: "#9AA4B2", False: ui.ACCENT},
                     labels={"limited_data": "Limited data", "stations": "Stations"})
        fig.update_layout(xaxis=dict(dtick=1))
        ui.chart(fig, 260)

with tab_months:
    prof = m.monthly_profile(df)
    with ui.card():
        fig = px.line(prof, x="month_name", y="aqi", markers=True, labels={"aqi": "Median AQI", "month_name": ""})
        fig.update_traces(line=dict(color=ui.ACCENT, width=3))
        ui.chart(fig, 380)
    s = m.scored(df)
    with ui.card():
        st.markdown("**Spread of daily AQI by season**")
        order = [x for x in m.SEASON_ORDER if x in s["season"].astype(str).unique()]
        sample = s.sample(min(len(s), 60000), random_state=1)
        fig = px.box(sample, x="season", y="aqi", category_orders={"season": order}, points=False,
                     labels={"aqi": "Daily AQI", "season": ""})
        fig.update_traces(marker_color=ui.ACCENT)
        ui.chart(fig, 360)
        st.caption("Boxes show the middle half of days; whiskers the usual range. Based on a random "
                   "sample of up to 60,000 station-days for speed.")

with tab_grid:
    mat = m.year_month_matrix(df)
    with ui.card():
        fig = px.imshow(mat, labels=dict(x="Month", y="Year", color="Median AQI"),
                        x=[m.MONTH_NAMES[i - 1] for i in mat.columns], y=mat.index.astype(str),
                        color_continuous_scale=["#2E8B57", "#8DBF3F", "#E5B92E", "#EE8A2A", "#D3362D", "#8E1B1B"],
                        zmin=0, zmax=400, aspect="auto", text_auto=".0f")
        ui.chart(fig, 520)
        st.caption("Each cell is the median AQI of all scored station-days in that month.")
ui.footer()
