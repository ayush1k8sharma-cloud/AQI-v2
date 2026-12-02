"""AQI India v2: entry point (Streamlit Community Cloud runs this file)."""

import streamlit as st

from app.components import inject_style

st.set_page_config(page_title="AQI India", page_icon=":material/air:", layout="wide")

V = "app/views/"
pages = [
    st.Page(V + "overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(V + "trends.py", title="Trends", icon=":material/show_chart:"),
    st.Page(V + "explore.py", title="Explore", icon=":material/travel_explore:"),
    st.Page(V + "pollutants.py", title="Pollutants", icon=":material/science:"),
    st.Page(V + "punjab.py", title="Punjab Spotlight", icon=":material/location_on:"),
    st.Page(V + "forecast.py", title="Forecast & Patterns", icon=":material/model_training:"),
    st.Page(V + "methodology.py", title="Methodology", icon=":material/fact_check:"),
    st.Page(V + "about.py", title="About", icon=":material/info:"),
]

inject_style()
st.navigation(pages, position="top").run()
