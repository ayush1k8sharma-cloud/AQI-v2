import plotly.express as px
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m
from core.aqi import CATEGORY_COLORS, CATEGORIES, POLLUTANT_LABELS

df_all = data.daily()
stations = data.stations()
ui.page_header("Explore", "States, cities and stations",
               "Rank states and cities, then drill down to a single monitoring station.")

years, _, season = ui.filter_bar(df_all, show_state=False)
df = m.filter_data(df_all, years, None, season)
if m.scored(df).empty:
    ui.empty_note()
    st.stop()

c1, c2 = st.columns(2)
with ui.card(c1):
    st.subheader("States")
    sr = m.state_ranking(df)
    fig = px.bar(sr, x="median_aqi", y="state", orientation="h", color="median_aqi",
                 color_continuous_scale=["#2E8B57", "#E5B92E", "#D3362D"], range_color=[30, 200],
                 hover_data={"stations": True, "days": True}, labels={"median_aqi": "Median AQI", "state": ""})
    fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
    ui.chart(fig, max(380, 22 * len(sr)))
    st.caption("States with at least 365 scored station-days. Stations whose state could not be "
               "recovered are left out.")
with ui.card(c2):
    st.subheader("Cities")
    cr = m.city_ranking(df)
    st.dataframe(cr.rename(columns={"city": "City", "state": "State", "median_aqi": "Median AQI",
                                    "stations": "Stations", "days": "Scored days"}),
                 hide_index=True, height=max(380, 22 * min(len(sr), 30)),
                 column_config={"Median AQI": st.column_config.ProgressColumn(
                     "Median AQI", format="%.0f", min_value=0, max_value=300)})
    st.caption("Cities with at least 365 scored station-days, worst first.")

st.subheader("Station drill-down")
s = m.scored(df)
st_list = stations[stations["station_code"].isin(s["station_code"].astype(str).unique())]
states = sorted(st_list["state"].unique())
c1, c2, c3 = st.columns(3)
default_state = states.index("Punjab") if "Punjab" in states else 0
pick_state = c1.selectbox("State", states, index=default_state, key="ex_state")
cities = sorted(st_list.loc[st_list["state"] == pick_state, "city"].unique())
pick_city = c2.selectbox("City", cities, key="ex_city")
opts = st_list[(st_list["state"] == pick_state) & (st_list["city"] == pick_city)]
labels = {r.station_code: f"{r.station_code} · {r.city}" for r in opts.itertuples()}
pick = c3.selectbox("Station", list(labels), format_func=labels.get, key="ex_station")

one = df[df["station_code"] == pick].sort_values("date")
one_s = m.scored(one)
meta = stations.set_index("station_code").loc[pick]
cols = st.columns(4)
ui.kpi(cols[0], "Median AQI", f"{one_s['aqi'].median():.0f}" if len(one_s) else "—",
       tone=ui.aqi_tone(one_s["aqi"].median()) if len(one_s) else "teal")
ui.kpi(cols[1], "Scored days", ui.fmt_int(len(one_s)), tone="violet")
ui.kpi(cols[2], "Days Poor or worse",
       f"{one_s['category'].isin(['Poor', 'Very Poor', 'Severe']).mean():.0%}" if len(one_s) else "—", tone="rose")
top = one_s["dominant"].astype(str).value_counts()
ui.kpi(cols[3], "Usual culprit", POLLUTANT_LABELS.get(top.index[0], "—") if len(top) else "—", tone="orange")
if not bool(meta["location_known"]):
    st.caption(f"Location note: {meta['state_source']}. The exact location of this station is not known.")

if len(one_s):
    with ui.card():
        roll = one_s.set_index("date")["aqi"].rolling("30D", min_periods=10).mean()
        fig = px.scatter(one_s, x="date", y="aqi", color="category", color_discrete_map=CATEGORY_COLORS,
                         category_orders={"category": CATEGORIES}, opacity=0.55,
                         labels={"aqi": "Daily AQI", "date": "", "category": ""})
        fig.update_traces(marker=dict(size=4))
        fig.add_scatter(x=roll.index, y=roll.values, mode="lines", name="30-day average",
                        line=dict(color="#9AA4B2", width=2))
        ui.chart(fig, 400)
    with ui.card():
        yrs = sorted(int(y) for y in one_s["year"].unique())
        h1, h2 = st.columns([2, 1])
        h1.markdown("**:material/calendar_month: AQI calendar**: every day, coloured by its category")
        yr = h2.selectbox("Year", yrs[::-1], key=f"ex_cal_{pick}", label_visibility="collapsed")
        ui.chart(ui.calendar_fig(one_s, yr), 240)
        ui.category_legend()
    c1, c2 = st.columns(2)
    with ui.card(c1):
        st.markdown("**Through the year**")
        prof = m.monthly_profile(one_s)
        fig = px.bar(prof, x="month_name", y="aqi", labels={"aqi": "Median AQI", "month_name": ""})
        fig.update_traces(marker_color=ui.ACCENT)
        ui.chart(fig, 300)
    with c1:
        pass
    with ui.card(c2):
        st.markdown("**Which pollutant sets the AQI**")
        ds = m.dominant_shares(one_s)
        fig = px.pie(ds, names="label", values="share", hole=0.55)
        ui.chart(fig, 300)
else:
    st.info("This station has no scored days in the selected years.")
ui.footer()
