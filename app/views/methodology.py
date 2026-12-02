import pandas as pd
import plotly.express as px
import streamlit as st

from app import components as ui
from app import data
from core import metrics as m
from core.aqi import AQI_POINTS, BREAKPOINTS, POLLUTANT_LABELS

ui.page_header("Methodology & data quality", "How every number is made",
               "What was measured, what was removed and why, how the AQI is calculated, "
               "and how the forecast model was built and tested.")
q = data.quality_summary()
meta = data.forecast_meta()

t1, t2, t3, t4 = st.tabs(["AQI method", "Cleaning & coverage", "Stations & states", "Model card"])

with t1:
    st.markdown(
        "**India's official CPCB method**, applied to every station-day:\n"
        "1. Average each pollutant over the right period: **24 hours** for PM2.5, PM10, NO₂, SO₂ and NH₃; "
        "the **highest 8-hour average** of the day for CO and ozone.\n"
        "2. A pollutant counts only if it has **at least 16 hours** of valid readings that day.\n"
        "3. Turn each concentration into a **sub-index** (0–500) with the breakpoint table below, "
        "interpolating linearly inside each band.\n"
        "4. The day's **AQI is the highest sub-index**, and the pollutant behind it is the "
        "*dominant pollutant*.\n"
        "5. The AQI is reported only if **at least 3 pollutants** were valid, one of them PM2.5 or PM10. "
        "It is capped at **500**.\n\n"
        "Nothing is filled in. A day without enough data is left out.")
    bp = pd.DataFrame(BREAKPOINTS, index=[f"AQI {a}" for a in AQI_POINTS]).T
    bp.index = [POLLUTANT_LABELS[i] + (" (mg/m³)" if i == "co" else " (µg/m³)") for i in bp.index]
    st.dataframe(bp, width="stretch")
    st.caption("Concentration at each AQI breakpoint. The 500 column is where the Severe band ends; "
               "anything higher is shown as 500.")
    ui.insight("What changed from version 1", tone="violet", icon=":material/compare_arrows:", body=
               "Version 1 filled every missing PM2.5 value with one national median (about 14.5% of all "
               "rows), used the US EPA formula with Indian category names, and averaged all stations "
               "together even as the network grew. Version 2 drops unmeasured days, uses the full "
               "multi-pollutant CPCB method, and shows trends on a fixed set of stations.")

with t2:
    cols = st.columns(4)
    ui.kpi(cols[0], "Raw readings", ui.fmt_int(q["raw_readings"]), "15-minute records", tone="teal")
    ui.kpi(cols[1], "Pollutant values checked", ui.fmt_int(q["values_before_checks"]), tone="violet")
    removed = q["values_before_checks"] - q["values_after_checks"]
    ui.kpi(cols[2], "Removed by sensor checks", ui.fmt_int(removed),
           f"{removed / q['values_before_checks']:.1%} of values", tone="rose")
    ui.kpi(cols[3], "Station-days scored", ui.fmt_int(q["station_days_with_aqi"]),
           f"of {ui.fmt_int(q['station_days_with_any_pollutant'])} with any data", tone="green")
    checks = pd.DataFrame({
        "Check": ["Negative values, or zero PM2.5 / PM10 / CO", "Stuck sensor: same value for 8+ hours",
                  "PM2.5 more than 5 µg/m³ above PM10 (impossible)", "At the logger ceiling (≥999 µg/m³, CO ≥50)"],
        "Values removed": [q["removed_negative_or_zero"], q["removed_stuck"],
                           q["removed_pm25_above_pm10"], q["removed_ceiling"]],
    })
    c1, c2 = st.columns([1, 1.3])
    with ui.card(c1):
        st.markdown("**Sensor checks (on 15-minute readings)**")
        st.dataframe(checks, hide_index=True, width="stretch",
                     column_config={"Values removed": st.column_config.NumberColumn(format="localized")})
        st.caption(f"{q['files']} station files processed, {q['files_with_errors']} failed. Any failure "
                   "is logged with the file name and reason.")
    with ui.card(c2):
        st.markdown("**Stations reporting each year**")
        cov = m.coverage_by_year(data.daily())
        fig = px.bar(cov, x="year", y="stations", color="limited_data",
                     color_discrete_map={True: "#9AA4B2", False: ui.ACCENT},
                     labels={"limited_data": f"Fewer than {m.LIMITED_DATA_STATIONS} stations"})
        fig.update_layout(xaxis=dict(dtick=1))
        ui.chart(fig, 300)
        st.caption("2009–2014 have only 1–8 stations, so charts default to 2015 onwards and mark "
                   "earlier years as limited data.")
    with st.expander("Per-station quality report"):
        st.dataframe(data.quality_by_station(), hide_index=True, width="stretch")

with t3:
    fixes = pd.Series(q["state_fixes"]).rename("Stations").rename_axis("How the state was found").reset_index()
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.dataframe(fixes, hide_index=True, width="stretch")
    with c2:
        st.markdown(
            "106 stations were filed under **Unknown/Unassigned** in the source data. They hide three problems:\n"
            "- **Real cities with no state** (Aizawl, Gangtok, Shimla…): state added from the city name.\n"
            "- **A pollution-control board instead of a city** (HSPCB = Haryana board, PCBA = Assam board…). "
            "The state comes from the board, but the city and location are unknown. These stations all "
            "shared one fake coordinate in central India, so they are **left off the maps**.\n"
            "- **Conflicting records**: 6 station codes (UN01–UN06) appear twice with different details. "
            "We can't tell which is right, so they stay *Unassigned*.\n\n"
            "- **Board names inside real states**: some stations in a known state also use a board name "
            "as their city (PB02 = 'PPCB'). Their state and location are kept; the city is marked unknown.\n\n"
            "Stations without a known city are never ranked as cities. That is why 'PCBA' no longer "
            "shows up as India's most polluted city.")
    st.dataframe(data.stations(), hide_index=True, width="stretch")

with t4:
    sc = meta["test_scores"]
    st.markdown(f"""
**Model:** LightGBM gradient-boosted trees, predicting a station's AQI for tomorrow (absolute-error objective).

**Inputs ({len(meta['features'])}):** today's AQI and pollutant levels, the last 2 days and 3- and 7-day averages,
today's humidity and wind, the calendar of the target day, the station's typical AQI (from training years
only) and its location and terrain.

**Data split by time:** train on target days up to 2022, tune (early stopping, error bands) on 2023,
then refit on 2009–2023 and test once on 2024.

**Results on 2024 ({meta['rows']['test']:,} station-days):**

| | Mean abs. error | RMSE | R² | Right category |
|---|---|---|---|---|
| LightGBM model | {sc['model']['mae']:.1f} | {sc['model']['rmse']:.1f} | {sc['model']['r2']:.3f} | {sc['model']['category_accuracy']:.1%} |
| Tomorrow = today | {sc['persistence']['mae']:.1f} | {sc['persistence']['rmse']:.1f} | {sc['persistence']['r2']:.3f} | {sc['persistence']['category_accuracy']:.1%} |
| Station's monthly median | {sc['climatology']['mae']:.1f} | {sc['climatology']['rmse']:.1f} | {sc['climatology']['r2']:.3f} | {sc['climatology']['category_accuracy']:.1%} |

**Limits:** no weather forecast inputs, so sudden changes (a dust storm, the first rain, a festival night)
are hard to predict. Error is largest in winter. Stations with little history get less accurate forecasts.
The "Try it" form fills in values it doesn't ask for with the station's typical level for the month.

**Not for:** health or policy decisions. It is a study project, not an official forecast.
""")
ui.footer()
