"""
readiness_score.py
------------------
Computes a Flood Readiness Score (0–100) per ward/district using an
XGBoost model trained on historical flood impact, infrastructure, and
early-warning compliance features.

Key features expected:
    - drainage_coverage_pct   : % of area with functional drainage
    - pump_count              : number of operational pumps in ward
    - early_warning_lag_hrs   : median lead time of early warnings (hours)
    - historical_flood_freq   : flood events per year (last 10 yrs)
    - avg_rainfall_mm         : average monsoon-season rainfall (mm)
    - population_density      : persons per sq km
    - low_lying_area_pct      : % area below flood datum
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

MODEL_PATH = Path("ml/models/readiness_score.pkl")
SCALER_PATH = Path("ml/models/readiness_scaler.pkl")

FEATURE_COLS = [
    "drainage_coverage_pct",
    "pump_count",
    "early_warning_lag_hrs",
    "historical_flood_freq",
    "avg_rainfall_mm",
    "population_density",
    "low_lying_area_pct",
]


def train(df: pd.DataFrame, target_col: str = "flood_impact_score") -> XGBRegressor:
    """
    Train the readiness score model.

    Args:
        df: Training DataFrame containing FEATURE_COLS and target_col.
        target_col: Column representing historical flood impact (inverse of readiness).

    Returns:
        Trained XGBRegressor model.
    """
    X = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    y = df[target_col].values

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    logger.info(f"Readiness model saved → {MODEL_PATH}")
    return model


def predict(df: pd.DataFrame, model: Optional[XGBRegressor] = None) -> pd.Series:
    """
    Predict Flood Readiness Scores (0–100) for each ward.

    Higher score = better prepared.

    Args:
        df: DataFrame with FEATURE_COLS.
        model: Pre-loaded model; loads from disk if None.

    Returns:
        pd.Series of readiness scores indexed like df.
    """
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No trained model found at {MODEL_PATH}. Run train() first.")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)

    X = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    X_scaled = scaler.transform(X)
    raw_scores = model.predict(X_scaled)

    # Invert impact → readiness, clip to [0, 100]
    readiness = np.clip(100 - raw_scores * 100, 0, 100)
    return pd.Series(readiness, index=df.index, name="readiness_score")
