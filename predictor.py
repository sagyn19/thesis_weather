from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from features import FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent


def find_model_file(filename: str) -> Path:
    candidates = [
        BASE_DIR / filename,
        BASE_DIR / "models" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Model file '{filename}' not found in {BASE_DIR} or {BASE_DIR / 'models'}."
    )


@st.cache_resource
def load_model(model_name: str, target_name: str):
    target = "temp" if target_name == "Temperature" else "pres"
    if model_name == "XGBoost":
        json_candidates = [
            BASE_DIR / f"xgb_model_{target}.json",
            BASE_DIR / "models" / f"xgb_model_{target}.json",
        ]
        json_path = next((p for p in json_candidates if p.exists()), None)
        if json_path is not None:
            model = xgb.XGBRegressor()
            model.load_model(json_path)
            return model, str(json_path)
        pkl_path = find_model_file(f"xgb_model_{target}.pkl")
        model = joblib.load(pkl_path)
        return model, str(pkl_path)

    pkl_path = find_model_file(f"rf_model_{target}.pkl")
    model = joblib.load(pkl_path)
    return model, str(pkl_path)


def predict_horizon(
    window_rows: pd.DataFrame, model_name: str, target_name: str
) -> np.ndarray:
    model, _ = load_model(model_name, target_name)

    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
    elif hasattr(model, "get_booster") and model.get_booster().feature_names:
        expected_cols = list(model.get_booster().feature_names)
    else:
        expected_cols = FEATURE_COLUMNS

    missing = [c for c in expected_cols if c not in window_rows.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = window_rows[expected_cols].astype("float32")
    return model.predict(X)