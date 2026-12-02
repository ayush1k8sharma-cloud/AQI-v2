import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import components as ui
from app import data
from core.aqi import CATEGORIES, category_of
from ml.features import FEATURE_LABELS, FEATURES, make_frame, single_row

ui.page_header("Machine learning", "Forecast & Patterns",
               "A **supervised** model that predicts tomorrow's AQI for a station, and an "
               "**unsupervised** model that groups stations by how their pollution behaves through the year.")

meta = data.forecast_meta()
sc = meta["test_scores"]
stations = data.stations()

tab_f, tab_c = st.tabs(["Next-day forecast", "Station clusters"])

@st.cache_data
def real_feature_rows(code: str) -> pd.DataFrame:
    """The exact features the model used for this station, every scored day (incl. the last one)."""
    d = data.daily()
    return make_frame(d[d["station_code"] == code], data.stations(), require_target=False)


def real_aqi_on(code: str, day: dt.date) -> float | None:
    d = data.daily()
    v = d.loc[(d["station_code"] == code) & (d["date"] == pd.Timestamp(day)), "aqi"]
    return float(v.iloc[0]) if len(v) and pd.notna(v.iloc[0]) else None


# ============================================================== forecast
with tab_f:
    c1, c2 = st.columns([1, 2])
    with ui.card(c1):
        st.subheader("Try it")
        st.caption("Enter today's readings for a station and get tomorrow's forecast.")
        typical = data.station_typical()
        opts = stations[stations["station_code"].isin(typical.index)].sort_values(["state", "city"])
        labels = {r.station_code: f"{r.city}, {r.state} ({r.station_code})" for r in opts.itertuples()}
        pref = opts[(opts["state"] == "Punjab") & (opts["city"] == "Amritsar")]["station_code"]
        default = list(labels).index(pref.iloc[0]) if len(pref) else 0
        code = st.selectbox("Station", list(labels), index=default, format_func=labels.get, key="fc_station")
        today = st.date_input("Today's date", dt.date(2024, 11, 3), min_value=dt.date(2009, 1, 1),
                              max_value=dt.date(2024, 12, 31), key="fc_date")
        prof = data.station_profile()
        p = prof[(prof["station_code"] == code) & (prof["month"] == today.month)]

        def typical_of(col, fallback):
            return float(p[col].iloc[0]) if len(p) and pd.notna(p[col].iloc[0]) else fallback

        real = real_feature_rows(code)
        row = real[real["date"] == pd.Timestamp(today)]
        have_real = len(row) == 1
        r = row.iloc[0] if have_real else None

        def real_or(col, fallback):
            return float(r[col]) if have_real and pd.notna(r[col]) else fallback

        typ_aqi = typical_of("aqi", 150.0)
        d_today = real_or("aqi_today", typ_aqi)
        d_yday = real_or("aqi_yesterday", d_today)
        d_pm25 = real_or("pm25_today", typical_of("pm25", 60.0))
        d_pm10 = real_or("pm10_today", typical_of("pm10", 120.0))
        if have_real:
            st.caption("Boxes are filled with this station's **real readings** for the chosen date. "
                       "Change them to try your own values.")
        else:
            st.caption("No scored reading for this station on this date, so the boxes show its typical "
                       "level for the month.")
        k = f"{code}_{today}"
        with st.form("try_it"):
            a, b = st.columns(2)
            aqi_today = a.number_input("Today's AQI", 0, 500, int(round(d_today)), key=f"fc_t_{k}")
            aqi_yday = b.number_input("Yesterday's AQI", 0, 500, int(round(d_yday)), key=f"fc_y_{k}")
            pm25 = a.number_input("Today's PM2.5 (µg/m³)", 0.0, 1000.0, float(round(d_pm25)), key=f"fc_p25_{k}")
            pm10 = b.number_input("Today's PM10 (µg/m³)", 0.0, 1000.0, float(round(d_pm10)), key=f"fc_p10_{k}")
            go_btn = st.form_submit_button("Predict tomorrow", type="primary", width="stretch")

        edited = not have_real or (aqi_today, aqi_yday, pm25, pm10) != (
            int(round(d_today)), int(round(d_yday)), float(round(d_pm25)), float(round(d_pm10)))
        if have_real:
            X = row.assign(station_typical_aqi=float(typical.get(code, np.nan)))[FEATURES].astype("float64")
            if edited:  # put the user's values in, keep everything else real
                dt_, dy = aqi_today - r["aqi_today"], aqi_yday - (r["aqi_yesterday"] if pd.notna(r["aqi_yesterday"]) else aqi_yday)
                X["aqi_today"], X["aqi_yesterday"] = aqi_today, aqi_yday
                X["pm25_today"], X["pm10_today"] = pm25, pm10
                X["aqi_change_1d"] = aqi_today - aqi_yday
                X["aqi_mean_3d"] = np.nanmean([aqi_today, aqi_yday, r["aqi_2days_ago"]])
                X["aqi_mean_7d"] = r["aqi_mean_7d"] + (dt_ + dy) / 7
        else:
            st_row = stations.set_index("station_code").loc[code].to_dict()
            st_row.update(station_code=code, station_typical_aqi=float(typical.get(code, np.nan)))
            X = single_row(st_row, prof, pd.Timestamp(today) + pd.Timedelta(days=1),
                           aqi_today, pm25, pm10, aqi_yesterday=aqi_yday)
        pred = float(np.clip(data.forecast_model().predict(X[FEATURES])[0], 0, 500))
        lo = max(0, pred + meta["prediction_interval_80"]["low"])
        hi = min(500, pred + meta["prediction_interval_80"]["high"])
        tomorrow = today + dt.timedelta(days=1)
        actual = real_aqi_on(code, tomorrow)
        with st.container(key=f"kpi-{ui.aqi_tone(pred)}-forecast"):
            st.caption(f"Forecast for {tomorrow:%d %b %Y}")
            st.metric("Tomorrow's AQI", f"{pred:.0f}", f"{pred - aqi_today:+.0f} vs today", delta_color="inverse")
            ui.aqi_badge(pred)
            st.caption(f"80% of past forecasts landed within **{lo:.0f}–{hi:.0f}** for a forecast like this.")
            if actual is not None:
                note = " (with your edited values)" if edited and have_real else ""
                st.markdown(f"**Actual AQI on {tomorrow:%d %b}: {actual:.0f}** · forecast{note} was off by "
                            f"**{abs(pred - actual):.0f}** points.")
            if have_real:
                st.caption("Everything the form doesn't ask for (NO₂, ozone, weather, 7-day average…) "
                           "uses the station's real readings up to this date.")
            else:
                st.caption("Values the form doesn't ask for use the station's typical level for this month.")

    with ui.card(c2):
        st.subheader("Predicted vs actual, 2024")
        st.caption("2024 is the test year: the model never saw it while being trained or tuned.")
        preds = data.forecast_predictions()
        one = preds[preds["station_code"] == code].sort_values("date")
        if len(one):
            fig = go.Figure()
            fig.add_scatter(x=one["date"], y=one["actual"], name="Actual", mode="lines",
                            line=dict(color="#9AA4B2", width=2))
            fig.add_scatter(x=one["date"], y=one["forecast"], name="Model forecast", mode="lines",
                            line=dict(color="#E07B39", width=2, dash="dot"))
            fig.update_layout(yaxis_title="AQI")
            ui.chart(fig, 330)
            mae_m = np.mean(np.abs(one["actual"] - one["forecast"]))
            mae_p = np.mean(np.abs(one["actual"] - one["persistence"]))
            st.caption(f"This station in 2024: model error ±{mae_m:.0f}, "
                       f"'tomorrow = today' error ±{mae_p:.0f} ({len(one)} days).")
        else:
            st.info("This station has no scored days in 2024 to compare against.")

    st.subheader("How good is it? (all stations, 2024)")
    cols = st.columns(4)
    gain_p = 1 - sc["model"]["mae"] / sc["persistence"]["mae"]
    gain_c = 1 - sc["model"]["mae"] / sc["climatology"]["mae"]
    ui.kpi(cols[0], "Model error", f"±{sc['model']['mae']:.1f}", "mean absolute error in AQI points",
           help="On average the forecast is this many AQI points away from the real value.", tone="teal")
    ui.kpi(cols[1], "Baseline: tomorrow = today", f"±{sc['persistence']['mae']:.1f}",
           f"model is {gain_p:.0%} better", tone="violet")
    ui.kpi(cols[2], "Baseline: monthly average", f"±{sc['climatology']['mae']:.1f}",
           f"model is {gain_c:.0%} better", tone="blue")
    ui.kpi(cols[3], "Right category", f"{sc['model']['category_accuracy']:.0%}",
           f"within one category: {sc['model']['within_one_category']:.0%}", tone="green")
    st.info("**Honest result.** Air quality changes slowly, so *tomorrow = today* is already a strong "
            f"forecast. The model beats it by {gain_p:.0%}. Bigger gains would need weather forecasts "
            "(wind, rain, temperature inversions), which this dataset does not include.", icon=":material/lightbulb:")

    c1, c2, c3 = st.columns([1.2, 1, 1])
    with ui.card(c1):
        st.markdown("**What the model relies on**")
        imp = data.feature_importance().head(10).copy()
        imp["label"] = imp["feature"].map(FEATURE_LABELS)
        fig = px.bar(imp, x="share", y="label", orientation="h",
                     labels={"share": "Share of importance", "label": ""})
        fig.update_traces(marker_color=ui.ACCENT)
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(tickformat=".0%"))
        ui.chart(fig, 360)
    with ui.card(c2):
        st.markdown("**Category confusion matrix (2024)**")
        cm = np.array(meta["confusion_matrix"]["matrix"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        short = ["Good", "Satis.", "Mod.", "Poor", "V.Poor", "Severe"]
        fig = px.imshow(pct, x=short, y=short, text_auto=".0%", zmin=0, zmax=1,
                        color_continuous_scale="Teal", labels=dict(x="Predicted", y="Actual", color="Share"))
        fig.update_layout(coloraxis_showscale=False)
        ui.chart(fig, 360)
    with ui.card(c3):
        st.markdown("**How it was tested**")
        fig = go.Figure()
        for name, x0, x1, col in [("Train 2009–2022", 2009, 2023, ui.ACCENT), ("Tune 2023", 2023, 2024, "#8FC3CB"),
                                  ("Test 2024", 2024, 2025, "#E07B39")]:
            fig.add_bar(y=["split"], x=[x1 - x0], base=[x0], orientation="h", name=name, marker_color=col,
                        hovertemplate=name)
        fig.update_layout(barmode="stack", yaxis=dict(visible=False), xaxis=dict(dtick=2, range=[2009, 2025]))
        ui.chart(fig, 150)
        st.markdown(
            f"- Split **by time**, never at random, so the model can't peek at the future.\n"
            f"- Every input uses only data up to *today*.\n"
            f"- Rows: {meta['rows']['train']:,} train · {meta['rows']['tune']:,} tune · {meta['rows']['test']:,} test.\n"
            f"- LightGBM, {meta['best_iteration']} trees, chosen by early stopping on 2023.\n"
            "- See *Methodology* for the full model card.")
        season = pd.DataFrame(meta["season_mae"]).T.rename(columns={"model": "Model", "persistence": "Today = tomorrow"})
        st.dataframe(season, width="stretch")

# ============================================================== clusters
with tab_c:
    cl = data.clusters()
    cp = data.cluster_profiles()
    cm_meta = data.cluster_meta()
    names = cp.set_index("cluster")["cluster_name"].to_dict()
    palette = dict(zip(sorted(names.values(), key=lambda n: list(names.values()).index(n)),
                       ["#3E9B4F", ui.ACCENT, "#E07B39", "#A23B72", "#7A5AC8", "#9AA4B2", "#C99A0E"]))
    st.caption(f"K-Means on each station's 12-month AQI pattern (level + shape) · {cm_meta['stations_clustered']} "
               f"stations · k = {cm_meta['chosen_k']} chosen by silhouette score "
               f"({cm_meta['k_scores'][str(cm_meta['chosen_k'])]['silhouette']:.2f}).")
    c1, c2 = st.columns([3, 2])
    with ui.card(c1):
        st.subheader("Pollution personalities")
        mp = cl.dropna(subset=["latitude"])
        fig = px.scatter_map(mp, lat="latitude", lon="longitude", color="cluster_name",
                             color_discrete_map=palette, zoom=3.4, center={"lat": 22.5, "lon": 80},
                             map_style=ui.map_style(), hover_name="city",
                             hover_data={"state": True, "mean_aqi": ":.0f", "latitude": False,
                                         "longitude": False, "cluster_name": False},
                             labels={"cluster_name": ""})
        fig.update_traces(marker=dict(size=9))
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, x=0))
        ui.chart(fig, 520)
    with ui.card(c2):
        st.subheader("Typical year of each group")
        long = cp.melt(id_vars=["cluster", "cluster_name"], var_name="month", value_name="aqi")
        long["month"] = long["month"].astype(int)
        fig = px.line(long.sort_values("month"), x="month", y="aqi", color="cluster_name", markers=True,
                      color_discrete_map=palette, labels={"aqi": "Median AQI", "month": "", "cluster_name": ""})
        fig.update_layout(xaxis=dict(tickvals=list(range(1, 13)),
                                     ticktext=["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]),
                          legend=dict(orientation="h", y=-0.25))
        ui.chart(fig, 500)
    cols = st.columns(len(names))
    for col, (cid, name) in zip(cols, sorted(names.items())):
        members = cl[cl["cluster"] == cid]
        top = members["state"].value_counts().head(3)
        with col:
            ui.insight(name, f"**{len(members)} stations** · mostly {', '.join(top.index)}",
                       tone=["green", "teal", "orange", "rose", "violet", "blue", "amber"][cid % 7],
                       icon=":material/hub:")
    with st.expander("How was k chosen?"):
        ks = pd.DataFrame(cm_meta["k_scores"]).T.reset_index().rename(columns={"index": "k"})
        fig = px.line(ks, x="k", y="silhouette", markers=True, labels={"silhouette": "Silhouette score"})
        fig.update_traces(line=dict(color=ui.ACCENT))
        ui.chart(fig, 260)
        st.caption("Higher silhouette = tighter, better-separated groups. The scores are close, which is "
                   "normal for real-world data: the groups are a useful summary, not hard boundaries.")
ui.footer()
