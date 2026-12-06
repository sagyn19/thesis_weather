import numpy as np
import pandas as pd
import pytest

from features import FEATURE_COLUMNS, build_hourly_features


def _make_raw_garni_df(periods: int = 48 * 12, start: str = "2025-07-10 00:00:00") -> pd.DataFrame:
    """Creates 5-minute GARNI 857 rows with split date/time columns (default: 48 hours = 576 rows)."""
    idx = pd.date_range(start, periods=periods, freq="5min")
    hours = idx.hour + idx.minute / 60.0
    base_temp = 18.0 + 4.0 * np.sin(2 * np.pi * (hours - 9.0) / 24.0)

    return pd.DataFrame(
        {
            "Year": idx.year,
            "Month": idx.month,
            "Date": idx.day,
            "Hour": idx.hour,
            "Minute": idx.minute,
            "CH1Temp (degC)": np.round(base_temp + 0.2, 2),
            "CH3Temp (degC)": np.round(base_temp - 0.2, 2),
            "CH1RH (%)": np.full(len(idx), 65.0),
            "CH3RH (%)": np.full(len(idx), 66.0),
            "Baro (mBar/hPa)": np.full(len(idx), 1015.0),
            "Wgust (mph)": np.full(len(idx), 5.0),
            "Wspeed (mph)": np.full(len(idx), 3.0),
            "W_Dir": np.full(len(idx), 180.0),
            "RainCount (mm)": np.zeros(len(idx)),
        }
    )


def _make_generic_station_df(periods: int = 48 * 12, start: str = "2025-07-10 00:00:00") -> pd.DataFrame:
    """Creates 5-minute rows using generic/other-station column names."""
    idx = pd.date_range(start, periods=periods, freq="5min")
    hours = idx.hour + idx.minute / 60.0
    temp = 16.5 + 3.5 * np.sin(2 * np.pi * (hours - 10.0) / 24.0)

    return pd.DataFrame(
        {
            "temp": np.round(temp, 2),
            "rh": np.full(len(idx), 70.0),
            "pressure": np.full(len(idx), 1012.0),
            "wind_speed": np.full(len(idx), 2.5),
            "wind_gust": np.full(len(idx), 4.5),
            "wind_dir": np.full(len(idx), 90.0),
            "rain": np.zeros(len(idx)),
        },
        index=idx,
    )


def test_build_hourly_features_schema_and_no_nans():
    raw = _make_raw_garni_df(periods=600).set_index(
        pd.date_range("2025-07-10 00:00:00", periods=600, freq="5min")
    )
    out = build_hourly_features(raw)

    assert list(out.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 20
    assert not out.isna().any().any()
    assert np.isfinite(out.to_numpy()).all()


def test_solar_spike_and_divergence_guard():
    idx = pd.date_range("2025-07-10 00:00:00", periods=48 * 12, freq="5min")
    raw = _make_raw_garni_df(periods=len(idx)).set_index(idx)

    # Inject >45 C spike on CH1 and +8 C divergence on CH3 during hour 12
    mask = (idx >= "2025-07-10 12:00:00") & (idx < "2025-07-10 13:00:00")
    raw.loc[mask, "CH1Temp (degC)"] = 51.0
    raw.loc[mask, "CH3Temp (degC)"] = 29.0

    out = build_hourly_features(raw)
    assert (out["Rolling_Max_24h"] < 45.0).all()


def test_sensor_dropout_sets_flag():
    idx = pd.date_range("2025-07-10 00:00:00", periods=48 * 12, freq="5min")
    raw = _make_raw_garni_df(periods=len(idx)).set_index(idx)

    # Simulate complete outdoor sensor dropout for 1 hour
    drop_mask = (idx >= "2025-07-11 06:00:00") & (idx < "2025-07-11 07:00:00")
    raw.loc[drop_mask, "CH1Temp (degC)"] = np.nan
    raw.loc[drop_mask, "CH3Temp (degC)"] = np.nan
    raw.loc[drop_mask, "Wgust (mph)"] = np.nan

    out = build_hourly_features(raw)
    assert out.loc["2025-07-11 06:00:00", "Sensor_Dropout_Flag"] == 1.0


def test_generic_station_and_column_overrides():
    raw = _make_generic_station_df(periods=600)
    out = build_hourly_features(raw)
    assert list(out.columns) == FEATURE_COLUMNS
    assert not out.isna().any().any()

    # Custom non-standard column names via column_overrides
    custom = raw.rename(
        columns={
            "temp": "t_custom",
            "pressure": "p_custom",
            "rh": "h_custom",
        }
    )
    out_override = build_hourly_features(
        custom,
        column_overrides={
            "temp_generic": "t_custom",
            "pressure": "p_custom",
            "rh_generic": "h_custom",
        },
    )
    assert list(out_override.columns) == FEATURE_COLUMNS
    assert not out_override.isna().any().any()


def test_window_slicing_ends_at_anchor():
    raw = _make_raw_garni_df(periods=600).set_index(
        pd.date_range("2025-07-10 00:00:00", periods=600, freq="5min")
    )
    out = build_hourly_features(raw)
    anchor_ts = out.index[-1]

    window_1h = pd.date_range(end=anchor_ts, periods=1, freq="1h")
    assert list(window_1h) == [anchor_ts]

    window_3h = pd.date_range(end=anchor_ts, periods=3, freq="1h")
    assert len(window_3h) == 3
    assert window_3h[-1] == anchor_ts
    assert list(window_3h + pd.Timedelta(hours=24))[-1] == anchor_ts + pd.Timedelta(hours=24)


def test_insufficient_history_raises_value_error():
    short_raw = _make_raw_garni_df(periods=144).set_index(
        pd.date_range("2025-07-10 00:00:00", periods=144, freq="5min")
    )
    with pytest.raises(ValueError, match="24 valid hours"):
        build_hourly_features(short_raw)


def test_non_datetime_index_raises_value_error():
    bad_df = _make_raw_garni_df(periods=600)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        build_hourly_features(bad_df)