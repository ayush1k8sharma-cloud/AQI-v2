import pandas as pd
import streamlit as st

from app import components as ui
from core.aqi import CATEGORIES, CATEGORY_RANGES, HEALTH_ADVICE

ui.page_header("About", "AQI categories & FAQ", "What the numbers mean, and how this project was built.")

st.subheader("AQI categories (CPCB)")
cols = st.columns(6)
for col, cat, rng in zip(cols, CATEGORIES, CATEGORY_RANGES):
    with col.container(border=True):
        st.markdown(f"**{cat}**")
        ui.aqi_badge({"Good": 25, "Satisfactory": 75, "Moderate": 150, "Poor": 250,
                      "Very Poor": 350, "Severe": 450}[cat])
        st.caption(f"AQI {rng}")
        st.markdown(HEALTH_ADVICE[cat])

st.subheader("FAQ")
faq = [
    ("What is the AQI?",
     "A single number from 0 to 500 that summarises how polluted the air is. India's version (CPCB) looks at "
     "seven pollutants and reports the worst one."),
    ("Why don't my numbers match an official AQI app?",
     "Apps usually show a live, rolling 24-hour value for one moment. This project scores whole calendar days "
     "from the archived station data, and leaves out days with too little data."),
    ("Why does the default view start in 2015?",
     "From 2009 to 2014 only 1–8 stations reported. An 'India average' from one station would be misleading. "
     "You can still choose those years with the year slider."),
    ("Why do some stations not appear on the map?",
     "Their location in the source data is a placeholder, not their real position. They still count in the "
     "national and state numbers."),
    ("Is the forecast reliable?",
     "It beats the simple 'tomorrow = today' rule, but only modestly, because no weather forecast is used. "
     "Treat it as a learning project, not a health warning service."),
    ("Where does the data come from?",
     "Continuous Ambient Air Quality Monitoring Stations run by the Central Pollution Control Board and state "
     "boards, as published in a public Kaggle dataset of station-level CSV files (15-minute readings)."),
]
for qn, ans in faq:
    with st.expander(qn):
        st.markdown(ans)

st.subheader("Project")
st.markdown(
    "**AQI India v2** · B.Tech Computer Science & Engineering (AI/ML) project, "
    "D.A.V. Institute of Engineering & Technology (DAVIET), Jalandhar · by **Ayush Sharma**.\n\n"
    "Built with Python, pandas, PyArrow, LightGBM, scikit-learn, Plotly and Streamlit. "
    "Source code, tests and the full pipeline are in the GitHub repository *AQI-v2*.")
ui.footer()
