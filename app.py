from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error
from features import build_hourly_features, detect_station_columns
from predictor import load_model, predict_horizon

st.set_page_config(page_title="Local Weather Forecaster", layout="wide")
st.title("Local Microclimate Weather Forecaster (+24h Model)")

uploaded = st.file_uploader("Upload weather station CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a GARNI 857 CSV file or a CSV from another weather station to begin.")
    st.stop()


def parse_raw_csv(file_bytes: bytes) -> pd.DataFrame:
    raw = pd.read_csv(BytesIO(file_bytes))
    raw.columns = raw.columns.str.strip()

    time_cols = {
        "Year": "year",
        "Month": "month",
        "Date": "day",
        "Hour": "hour",
        "Minute": "minute",
    }
    if all(c in raw.columns for c in time_cols):
        raw["Timestamp"] = pd.to_datetime(
            raw[list(time_cols.keys())].rename(columns=time_cols), errors="coerce"
        )
    else:
        ts_col = next(
            (c for c in raw.columns if c.lower() in {"timestamp", "datetime", "date_time", "time"}),
            None,
        )
        if ts_col is None:
            raise ValueError(
                "CSV must contain Year/Month/Date/Hour/Minute columns or a Timestamp/DateTime column."
            )
        raw["Timestamp"] = pd.to_datetime(raw[ts_col], errors="coerce")

    raw = raw.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    raw = raw[~raw["Timestamp"].duplicated(keep="last")].set_index("Timestamp")
    return raw


try:
    base_raw_df = parse_raw_csv(uploaded.getvalue())
except Exception as err:
    st.error(f"Failed to parse CSV timestamps: {err}")
    st.stop()

st.sidebar.header("Forecast Configuration")
model_name = st.sidebar.selectbox("Model", ["XGBoost", "Random Forest"], index=0)
target_name = st.sidebar.selectbox("Target Variable", ["Temperature", "Pressure"], index=0)

try:
    _, resolved_path = load_model(model_name, target_name)
    st.sidebar.caption(f"Loaded model: {resolved_path}")
except FileNotFoundError as err:
    st.sidebar.error(str(err))
    st.stop()

detected_cols = detect_station_columns(base_raw_df)
all_csv_cols = [None] + list(base_raw_df.columns)

with st.sidebar.expander("Station Column Mapping (Other Stations)", expanded=False):
    temp_override = st.selectbox(
        "Temperature Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["temp_generic"])
        if detected_cols["temp_generic"] in all_csv_cols
        else 0,
    )
    pres_override = st.selectbox(
        "Pressure Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["pressure"])
        if detected_cols["pressure"] in all_csv_cols
        else 0,
    )
    rh_override = st.selectbox(
        "Humidity Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["rh_generic"])
        if detected_cols["rh_generic"] in all_csv_cols
        else 0,
    )
    wspeed_override = st.selectbox(
        "Wind Speed Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["wind_speed"])
        if detected_cols["wind_speed"] in all_csv_cols
        else 0,
    )
    wgust_override = st.selectbox(
        "Wind Gust Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["wind_gust"])
        if detected_cols["wind_gust"] in all_csv_cols
        else 0,
    )
    wdir_override = st.selectbox(
        "Wind Direction Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["wind_dir"])
        if detected_cols["wind_dir"] in all_csv_cols
        else 0,
    )
    rain_override = st.selectbox(
        "Rain Column",
        all_csv_cols,
        index=all_csv_cols.index(detected_cols["rain"])
        if detected_cols["rain"] in all_csv_cols
        else 0,
    )

overrides = {
    "temp_generic": temp_override,
    "pressure": pres_override,
    "rh_generic": rh_override,
    "wind_speed": wspeed_override,
    "wind_gust": wgust_override,
    "wind_dir": wdir_override,
    "rain": rain_override,
}


@st.cache_data
def featurize_cached(raw_indexed: pd.DataFrame, ov: dict) -> pd.DataFrame:
    return build_hourly_features(raw_indexed, column_overrides=ov)


try:
    hourly_df = featurize_cached(base_raw_df, overrides)
except Exception as err:
    st.error(f"Failed to build hourly features: {err}")
    st.stop()

st.success(
    f"Loaded {len(base_raw_df):,} raw rows -> {len(hourly_df):,} valid hourly feature rows."
)

valid_anchors = []
hourly_index_set = set(hourly_df.index)
for ts in hourly_df.index:
    window_check = pd.date_range(end=ts, periods=24, freq="1h")
    if all(t in hourly_index_set for t in window_check):
        valid_anchors.append(ts)

if not valid_anchors:
    st.error("No timestamp in this CSV has 24 consecutive valid hourly rows.")
    st.stop()

anchor_strs = [ts.strftime("%Y-%m-%d %H:%M") for ts in valid_anchors]
col1, col2 = st.columns([2, 1])
with col1:
    selected_str = st.selectbox(
        "Forecast Anchor Time (t):",
        anchor_strs,
        index=len(anchor_strs) - 1,
        help="Latest anchor t produces a +24h forecast at t + 24h.",
    )
with col2:
    window_hours = st.slider(
        "Window Steps Ending at Anchor (Hours):",
        min_value=1,
        max_value=24,
        value=24,
        help="Selects the last N hours ending at t (e.g., N=1 predicts t+24h from row t; N=24 predicts across [t-23h..t]+24h).",
    )

if st.button(f"Run Forecast ({window_hours}h Window -> +24h Target)", type="primary"):
    anchor_ts = pd.to_datetime(selected_str)
    input_window = pd.date_range(end=anchor_ts, periods=window_hours, freq="1h")
    window_rows = hourly_df.loc[input_window]

    preds = predict_horizon(window_rows, model_name, target_name)
    target_timestamps = window_rows.index + pd.Timedelta(hours=24)

    unit = "C" if target_name == "Temperature" else "hPa"
    history_window = pd.date_range(end=anchor_ts, periods=48, freq="1h")
    hist_series = hourly_df.reindex(history_window)[target_name].rename("Historical Observed")
    pred_series = pd.Series(preds, index=target_timestamps, name="Model Forecast (+24h)")
    actual_future = hourly_df.reindex(target_timestamps)[target_name].rename("Actual Observed")
    chart_df = pd.concat([hist_series, pred_series, actual_future], axis=1)

    st.subheader(f"{target_name} Forecast ({unit})")
    st.line_chart(chart_df)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"Forecast at {target_timestamps[-1].strftime('%Y-%m-%d %H:%M')}",
        f"{preds[-1]:.2f} {unit}",
    )
    m2.metric(
        f"Observed at Anchor ({anchor_ts.strftime('%H:%M')})",
        f"{hourly_df.loc[anchor_ts, target_name]:.2f} {unit}",
    )

    valid_eval = pd.DataFrame({"pred": pred_series, "actual": actual_future}).dropna()
    if not valid_eval.empty:
        rmse = float(np.sqrt(mean_squared_error(valid_eval["actual"], valid_eval["pred"])))
        mae = float(mean_absolute_error(valid_eval["actual"], valid_eval["pred"]))
        m3.metric("Window RMSE / MAE", f"{rmse:.2f} / {mae:.2f} {unit}")
    else:
        m3.metric("Window RMSE / MAE", "N/A (future beyond CSV)")

    with st.expander("Inspect Forecast Table"):
        table_df = pd.DataFrame(
            {
                "Input Timestamp (t_i)": window_rows.index,
                "Forecast Timestamp (t_i + 24h)": target_timestamps,
                f"Forecast ({unit})": np.round(preds, 2),
                f"Actual ({unit})": np.round(actual_future.values, 2),
            }
        )
        st.dataframe(table_df, use_container_width=True)