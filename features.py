import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "Pressure",
    "WindSpeed",
    "WindGust",
    "Wind_Sin",
    "Wind_Cos",
    "Sensor_Dropout_Flag",
    "Hour_Sin",
    "Hour_Cos",
    "Day_Sin",
    "Day_Cos",
    "Temp_Lag_24h",
    "Pressure_Lag_24h",
    "Rolling_Mean_24h",
    "Rolling_Min_24h",
    "Rolling_Max_24h",
    "Rain_Last_24h",
    "Pressure_Delta_3h",
    "Dew_Point",
]

CANDIDATE_ALIASES = {
    "temp_ch1": ["CH1Temp (degC)", "ch1temp", "out_temp", "outside_temp", "temp_out"],
    "temp_ch3": ["CH3Temp (degC)", "ch3temp"],
    "temp_generic": ["Temperature", "Temp", "temp", "temperature", "t_out", "temp_c"],
    "rh_ch1": ["CH1RH (%)", "ch1rh", "out_rh", "outside_rh"],
    "rh_ch3": ["CH3RH (%)", "ch3rh"],
    "rh_generic": ["Humidity", "RH", "humidity", "rh", "rel_humidity"],
    "pressure": ["Baro (mBar/hPa)", "Pressure", "pressure", "baro", "barometer", "hpa", "mbar"],
    "wind_speed": ["Wspeed (mph)", "WindSpeed", "wind_speed", "wspeed", "wind", "wind_mps"],
    "wind_gust": ["Wgust (mph)", "WindGust", "wind_gust", "wgust", "gust"],
    "wind_dir": ["W_Dir", "WindDir", "Wind_Dir", "wind_dir", "wdir", "wind_deg"],
    "rain": ["RainCount (mm)", "Rain", "Rain_1h", "rain", "rainfall", "precip", "precipitation"],
}


def _match_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        low = cand.strip().lower()
        if low in lower_map:
            return lower_map[low]
    return None


def detect_station_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Detects GARNI 857 or generic weather station columns."""
    return {
        "temp_ch1": _match_column(df, CANDIDATE_ALIASES["temp_ch1"]),
        "temp_ch3": _match_column(df, CANDIDATE_ALIASES["temp_ch3"]),
        "temp_generic": _match_column(df, CANDIDATE_ALIASES["temp_generic"]),
        "rh_ch1": _match_column(df, CANDIDATE_ALIASES["rh_ch1"]),
        "rh_ch3": _match_column(df, CANDIDATE_ALIASES["rh_ch3"]),
        "rh_generic": _match_column(df, CANDIDATE_ALIASES["rh_generic"]),
        "pressure": _match_column(df, CANDIDATE_ALIASES["pressure"]),
        "wind_speed": _match_column(df, CANDIDATE_ALIASES["wind_speed"]),
        "wind_gust": _match_column(df, CANDIDATE_ALIASES["wind_gust"]),
        "wind_dir": _match_column(df, CANDIDATE_ALIASES["wind_dir"]),
        "rain": _match_column(df, CANDIDATE_ALIASES["rain"]),
    }


def _to_numeric_series(df: pd.DataFrame, col_name: str | None) -> pd.Series:
    if col_name is None or col_name not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    cleaned = df[col_name].astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _fuse_temperature_dual(t1: pd.Series, t3: pd.Series) -> pd.Series:
    """Geometry-aware sensor fusion: <45 C bound, >3 C divergence min-shade selection."""
    t1_valid = t1.where((t1 < 45.0) & (t1 > -40.0))
    t3_valid = t3.where((t3 < 45.0) & (t3 > -40.0))

    both_valid = t1_valid.notna() & t3_valid.notna()
    divergent = both_valid & ((t1_valid - t3_valid).abs() > 3.0)

    fused = pd.Series(np.nan, index=t1.index, dtype=float)
    fused[both_valid & ~divergent] = 0.5 * (
        t1_valid[both_valid & ~divergent] + t3_valid[both_valid & ~divergent]
    )
    fused[divergent] = np.minimum(t1_valid[divergent], t3_valid[divergent])
    fused[t1_valid.notna() & t3_valid.isna()] = t1_valid[t1_valid.notna() & t3_valid.isna()]
    fused[t3_valid.notna() & t1_valid.isna()] = t3_valid[t3_valid.notna() & t1_valid.isna()]

    return fused.interpolate(method="time", limit=6)


def build_hourly_features(
    raw_df: pd.DataFrame, column_overrides: dict[str, str | None] | None = None
) -> pd.DataFrame:
    """Replicates cleaning, hourly resampling, and 20-feature engineering for GARNI 857 or other stations."""
    df = raw_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex.")
    df = df.sort_index()

    detected = detect_station_columns(df)
    if column_overrides:
        for k, v in column_overrides.items():
            if v:
                detected[k] = v

    t1 = _to_numeric_series(df, detected["temp_ch1"])
    t3 = _to_numeric_series(df, detected["temp_ch3"])
    t_gen = _to_numeric_series(df, detected["temp_generic"])

    rh1 = _to_numeric_series(df, detected["rh_ch1"])
    rh3 = _to_numeric_series(df, detected["rh_ch3"])
    rh_gen = _to_numeric_series(df, detected["rh_generic"])

    baro = _to_numeric_series(df, detected["pressure"])
    wspeed = _to_numeric_series(df, detected["wind_speed"])
    wgust = _to_numeric_series(df, detected["wind_gust"])
    wdir = _to_numeric_series(df, detected["wind_dir"])
    rain = _to_numeric_series(df, detected["rain"])

    has_any_temp = t1.notna() | t3.notna() | t_gen.notna()
    if not has_any_temp.any():
        raise ValueError(
            "No temperature column found or all values are non-numeric. Please select a temperature column in the sidebar."
        )
    if not baro.notna().any():
        raise ValueError(
            "No barometric pressure column found or all values are non-numeric. Please select a pressure column in the sidebar."
        )

    dropout_raw = (
        wgust.isna()
        | rain.isna()
        | (~has_any_temp)
    ).astype(float)

    wgust_filled = wgust.fillna(0.0)
    rain_filled = rain.fillna(0.0)
    wspeed_interp = wspeed.fillna(0.0).interpolate(method="time", limit=6)

    if t1.notna().any() or t3.notna().any():
        temp_series = _fuse_temperature_dual(t1, t3)
        if t_gen.notna().any():
            temp_series = temp_series.fillna(t_gen.where((t_gen < 45.0) & (t_gen > -40.0)))
    else:
        temp_series = (
            t_gen.where((t_gen < 45.0) & (t_gen > -40.0))
            .interpolate(method="time", limit=6)
        )

    if rh1.notna().any() or rh3.notna().any():
        rh_series = rh1.fillna(rh3)
        if rh_gen.notna().any():
            rh_series = rh_series.fillna(rh_gen)
    else:
        rh_series = rh_gen

    rh_series = rh_series.interpolate(method="time", limit=6, limit_direction="both").fillna(50.0)

    wd_rad = wdir.fillna(0.0) * np.pi / 180.0
    wind_sin = np.sin(wd_rad)
    wind_cos = np.cos(wd_rad)

    staged = pd.DataFrame(
        {
            "Temperature": temp_series,
            "Humidity": rh_series,
            "Pressure": baro,
            "WindSpeed": wspeed_interp,
            "WindGust": wgust_filled,
            "Rain_1h": rain_filled,
            "Wind_Sin": wind_sin,
            "Wind_Cos": wind_cos,
            "_dropout_raw": dropout_raw,
        },
        index=df.index,
    )

    df_hourly = staged.resample("1h").agg(
        {
            "Temperature": "mean",
            "Humidity": "mean",
            "Pressure": "mean",
            "WindSpeed": "mean",
            "WindGust": "max",
            "Rain_1h": "sum",
            "Wind_Sin": "mean",
            "Wind_Cos": "mean",
            "_dropout_raw": "max",
        }
    )
    df_hourly.rename(columns={"_dropout_raw": "Sensor_Dropout_Flag"}, inplace=True)

    for col in ["Temperature", "Humidity", "Pressure", "WindSpeed", "Wind_Sin", "Wind_Cos"]:
        df_hourly[col] = df_hourly[col].interpolate(method="time", limit=2)

    df_hourly["WindGust"] = df_hourly["WindGust"].fillna(0.0)
    df_hourly["Rain_1h"] = df_hourly["Rain_1h"].fillna(0.0)
    df_hourly["Sensor_Dropout_Flag"] = (
        df_hourly["Sensor_Dropout_Flag"].fillna(1.0).clip(0.0, 1.0)
    )

    df_hourly["Hour_Sin"] = np.sin(2 * np.pi * df_hourly.index.hour / 24.0)
    df_hourly["Hour_Cos"] = np.cos(2 * np.pi * df_hourly.index.hour / 24.0)
    df_hourly["Day_Sin"] = np.sin(2 * np.pi * df_hourly.index.dayofyear / 365.25)
    df_hourly["Day_Cos"] = np.cos(2 * np.pi * df_hourly.index.dayofyear / 365.25)

    df_hourly["Temp_Lag_24h"] = df_hourly["Temperature"].shift(24)
    df_hourly["Pressure_Lag_24h"] = df_hourly["Pressure"].shift(24)

    df_hourly["Rolling_Mean_24h"] = (
        df_hourly["Temperature"].rolling(window=24, min_periods=18).mean()
    )
    df_hourly["Rolling_Min_24h"] = (
        df_hourly["Temperature"].rolling(window=24, min_periods=18).min()
    )
    df_hourly["Rolling_Max_24h"] = (
        df_hourly["Temperature"].rolling(window=24, min_periods=18).max()
    )
    df_hourly["Rain_Last_24h"] = (
        df_hourly["Rain_1h"].rolling(window=24, min_periods=18).sum()
    )

    df_hourly["Pressure_Delta_3h"] = df_hourly["Pressure"].diff(3).fillna(0.0)

    a, b = 17.625, 243.04
    rh_clipped = df_hourly["Humidity"].clip(lower=0.1, upper=100.0)
    gamma = np.log(rh_clipped / 100.0) + (a * df_hourly["Temperature"]) / (
        b + df_hourly["Temperature"]
    )
    df_hourly["Dew_Point"] = (b * gamma) / (a - gamma)

    df_clean = df_hourly[FEATURE_COLUMNS].dropna()
    if df_clean.empty:
        raise ValueError("Not enough valid continuous data (need at least 24 valid hours).")

    return df_clean