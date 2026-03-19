"""
readiness_score.py
==================
FloodIQ — XGBoost-based Ward Flood Readiness Scorer.

Public API
----------
train_readiness_model(features_df)          -> XGBClassifier  (+ saves .pkl)
score_wards(model, features_df, city)       -> pd.DataFrame   (+ saves .csv)

Pipeline
--------
Input:  data/feature_store_{city}.parquet   (from ingestion.fetch_data)
Output: ml/models/xgb_readiness.pkl
        data/readiness_scores_{city}.csv

Readiness score = (1 - flood_probability) × 100
Risk labels:
    86–100  → READY
    61–85   → MODERATE
    31–60   → AT_RISK
    0–30    → CRITICAL

Usage
-----
    python -m ml.readiness_score            # trains + scores Mumbai
    python -m ml.readiness_score Chennai    # trains + scores Chennai
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "ml" / "models"
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "xgb_readiness.pkl"

# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------
# Maps the canonical feature name required by the model → actual column names
# that exist in the feature store.  The second element is used as a fallback
# column if the first is absent, or a (low, high) tuple to generate synthetic
# values via uniform sampling.
_FEATURE_MAP: dict[str, str | Tuple[float, float]] = {
    "avg_rainfall_mm_per_monsoon":  "avg_rainfall_mm_per_monsoon",   # direct
    "max_3day_rainfall_mm":         "max_3day_rainfall_mm",           # direct
    "drain_sink_point_count":       "low_lying_sink_count",           # alias
    "terrain_avg_slope":            (0.5, 5.0),                       # synthetic
    "complaint_count_last_year":    "complaint_count",                # alias
    "unresolved_complaint_ratio":   "unresolved_ratio",               # alias
    "avg_resolution_days":          "avg_resolution_days",            # direct
    "population_density":           "population",                     # proxy
    "drain_coverage_ratio":         (0.3, 0.9),                       # synthetic
    "historical_flood_count":       "total_flood_years",              # alias
}

FEATURE_COLS = list(_FEATURE_MAP.keys())  # model always sees these 10 names


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_features(df: pd.DataFrame, rng_seed: int = 42) -> pd.DataFrame:
    """
    Build the 10-column model-input frame from a raw feature-store DataFrame.

    • Direct mappings are copied as-is.
    • Alias mappings rename an existing column.
    • Tuple entries generate synthetic uniform values when the column is absent.
    • All NaNs are filled with the column median before returning.
    """
    rng = np.random.default_rng(rng_seed)
    out = pd.DataFrame(index=df.index)

    for feat, src in _FEATURE_MAP.items():
        if isinstance(src, tuple):
            lo, hi = src
            if feat in df.columns:
                out[feat] = df[feat]
            else:
                logger.warning(
                    f"[features] '{feat}' not found — generating SYNTHETIC "
                    f"Uniform({lo}, {hi}) values."
                )
                out[feat] = rng.uniform(lo, hi, size=len(df))
        else:
            if src in df.columns:
                out[feat] = df[src].values
            elif feat in df.columns:
                out[feat] = df[feat].values
            else:
                logger.warning(
                    f"[features] '{feat}' (alias '{src}') not found — filling with 0."
                )
                out[feat] = 0.0

    # Fill remaining NaNs with column medians
    medians = out.median()
    out = out.fillna(medians)
    return out


def _derive_label(df: pd.DataFrame) -> pd.Series:
    """
    Derive binary flood label from the feature store.

    Strategy (in priority order):
    1. Use 'flooded_this_monsoon' if it exists.
    2. Threshold 'flood_frequency' > 0.25  (flooded >25% of years).
    3. Threshold 'flood_risk_proxy' > 0.50.
    4. Fall back to all-zeros with a warning.
    """
    if "flooded_this_monsoon" in df.columns:
        logger.info("[label] Using existing 'flooded_this_monsoon' column.")
        return df["flooded_this_monsoon"].astype(int)

    if "flood_frequency" in df.columns:
        logger.info("[label] Deriving label from flood_frequency > 0.25.")
        return (df["flood_frequency"] > 0.25).astype(int)

    if "flood_risk_proxy" in df.columns:
        logger.warning("[label] Deriving label from flood_risk_proxy > 0.50.")
        return (df["flood_risk_proxy"] > 0.50).astype(int)

    logger.warning("[label] ⚠ No label source found — using all-zero labels.")
    return pd.Series(np.zeros(len(df), dtype=int), index=df.index)


def _risk_label(score: float) -> str:
    if score <= 30:
        return "CRITICAL"
    if score <= 60:
        return "AT_RISK"
    if score <= 85:
        return "MODERATE"
    return "READY"


def _time_split(
    X: pd.DataFrame,
    y: pd.Series,
    n_years: int = 10,
    train_years: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Simulate a time-based train/test split.

    The feature store is ward-level (one row per ward), not time-series.
    We therefore simulate a temporal split by treating rows as if they
    were ordered across years: the first  train_years/n_years fraction
    of rows form the train set and the remainder form the test set.

    This mirrors the intent of "first 8 years train, last 2 years test"
    when the underlying NDMA data covers 10 years (2014–2023).
    """
    n_total = len(X)
    split_idx = max(1, int(n_total * train_years / n_years))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test


# ===========================================================================
# 1. train_readiness_model
# ===========================================================================

def train_readiness_model(
    features_df: pd.DataFrame,
    n_years: int = 10,
    train_years: int = 8,
    save_model: bool = True,
) -> XGBClassifier:
    """
    Train an XGBClassifier flood readiness model.

    Parameters
    ----------
    features_df : pd.DataFrame
        Raw feature-store DataFrame (output of build_feature_store).
    n_years : int
        Total years of NDMA history (used for time-split ratio).
    train_years : int
        Number of years used for training (remaining are test).
    save_model : bool
        Whether to persist the trained model to MODEL_PATH.

    Returns
    -------
    XGBClassifier  (fitted)

    Side effects
    ------------
    Prints train/test AUC to stdout.
    Saves model to  ml/models/xgb_readiness.pkl  when save_model=True.
    """
    logger.info("═══ Training Flood Readiness Model ═══")

    X = _resolve_features(features_df)
    y = _derive_label(features_df)

    pos   = y.sum()
    neg   = len(y) - pos
    spw   = neg / pos if pos > 0 else 1.0        # scale_pos_weight for imbalance
    logger.info(f"[train] Class distribution — positive: {pos}, negative: {neg}, scale_pos_weight: {spw:.2f}")

    # ── Time-based split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = _time_split(X, y, n_years, train_years)
    logger.info(f"[train] Split → train={len(X_train)}, test={len(X_test)}")

    # ── Model ───────────────────────────────────────────────────────────────
    model = XGBClassifier(
        n_estimators        = 400,
        max_depth           = 4,
        learning_rate       = 0.05,
        subsample           = 0.8,
        colsample_bytree    = 0.8,
        min_child_weight    = 3,
        gamma               = 0.1,
        reg_alpha           = 0.05,
        reg_lambda          = 1.0,
        scale_pos_weight    = spw,
        use_label_encoder   = False,
        eval_metric         = "auc",
        random_state        = 42,
        n_jobs              = -1,
    )

    eval_set = [(X_train.values, y_train.values), (X_test.values, y_test.values)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            X_train.values,
            y_train.values,
            eval_set     = eval_set,
            verbose      = False,
        )

    # ── Evaluation ──────────────────────────────────────────────────────────
    if len(y_test) > 0 and y_test.nunique() > 1:
        prob_test = model.predict_proba(X_test.values)[:, 1]
        auc       = roc_auc_score(y_test, prob_test)
        print(f"\n{'─'*50}")
        print(f"  Train size : {len(X_train)}   Test size : {len(X_test)}")
        print(f"  Test AUC   : {auc:.4f}")
        print(f"{'─'*50}")
        pred_test = (prob_test >= 0.5).astype(int)
        print(classification_report(y_test, pred_test, target_names=["Not Flooded", "Flooded"], zero_division=0))
    else:
        logger.warning("[train] Test set too small or single-class — skipping AUC report.")
        auc = None

    # Cross-validated AUC on full data (because ward-level datasets are small)
    if len(X) >= 5:
        cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_auc = []
        for tr_idx, val_idx in cv.split(X.values, y.values):
            m = XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                use_label_encoder=False, eval_metric="auc",
                random_state=42, n_jobs=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X.values[tr_idx], y.values[tr_idx], verbose=False)
            if y.values[val_idx].sum() > 0:
                p = m.predict_proba(X.values[val_idx])[:, 1]
                cv_auc.append(roc_auc_score(y.values[val_idx], p))

        if cv_auc:
            print(f"  5-Fold CV AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")

    # Refit on full data so the saved model benefits from all samples
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X.values, y.values, verbose=False)

    # Feature importances
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\n  Feature importances (gain):")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 40)
        print(f"    {feat:<40} {bar} {imp:.4f}")
    print()

    # ── Persist ─────────────────────────────────────────────────────────────
    if save_model:
        payload = {
            "model":        model,
            "feature_cols": FEATURE_COLS,
            "feature_map":  _FEATURE_MAP,
            "medians":      X.median().to_dict(),
            "auc":          auc,
        }
        joblib.dump(payload, MODEL_PATH)
        logger.info(f"[train] ✓ Model saved → {MODEL_PATH}")

    return model


# ===========================================================================
# 2. score_wards
# ===========================================================================

def score_wards(
    model: XGBClassifier,
    features_df: pd.DataFrame,
    city: str = "city",
) -> pd.DataFrame:
    """
    Score all wards and return a ranked readiness DataFrame.

    Parameters
    ----------
    model        : Fitted XGBClassifier (from train_readiness_model).
    features_df  : Raw feature-store DataFrame (same schema as training input).
    city         : City name — used for the output CSV filename.

    Returns
    -------
    pd.DataFrame with columns:
        ward_id, flood_probability, readiness_score, risk_label
    Sorted by readiness_score ascending (worst wards first).

    Side effects
    ------------
    Saves CSV to  data/readiness_scores_{city}.csv
    """
    logger.info(f"[score] Scoring {len(features_df)} wards for {city}")

    X     = _resolve_features(features_df)
    probs = model.predict_proba(X.values)[:, 1]   # P(flooded)

    scores = (1.0 - probs) * 100.0                 # readiness = 1 - P(flood)
    scores = np.clip(scores, 0.0, 100.0)

    result = pd.DataFrame({
        "ward_id":          features_df["ward_id"].values if "ward_id" in features_df.columns
                            else [f"W{i+1:02d}" for i in range(len(features_df))],
        "flood_probability": np.round(probs, 4),
        "readiness_score":   np.round(scores, 2),
    })

    result["risk_label"] = result["readiness_score"].apply(_risk_label)

    result = result.sort_values("readiness_score", ascending=True).reset_index(drop=True)

    # ── Save CSV ─────────────────────────────────────────────────────────────
    out_path = DATA_DIR / f"readiness_scores_{city.lower()}.csv"
    result.to_csv(out_path, index=False)
    logger.info(f"[score] ✓ Scores saved → {out_path}")

    return result


# ===========================================================================
# Convenience loader
# ===========================================================================

def load_model() -> XGBClassifier:
    """Load the saved model from disk. Raises FileNotFoundError if not trained yet."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model found at {MODEL_PATH}. Run train_readiness_model() first."
        )
    payload = joblib.load(MODEL_PATH)
    return payload["model"]


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    city = sys.argv[1] if len(sys.argv) > 1 else "Mumbai"
    city_key = city.lower()

    parquet_path = DATA_DIR / f"feature_store_{city_key}.parquet"
    if not parquet_path.exists():
        print(f"[ERROR] Feature store not found: {parquet_path}")
        print("        Run:  python -m ingestion.fetch_data first.")
        sys.exit(1)

    print(f"\n{'═'*55}")
    print(f"  FloodIQ — Readiness Model  |  City: {city}")
    print(f"{'═'*55}")

    features_df = pd.read_parquet(parquet_path)
    print(f"  Loaded feature store: {features_df.shape}\n")

    # ── Train ────────────────────────────────────────────────────────────────
    model = train_readiness_model(features_df)

    # ── Score ────────────────────────────────────────────────────────────────
    scores_df = score_wards(model, features_df, city=city_key)

    # ── Report: top-5 worst wards ────────────────────────────────────────────
    print(f"\n{'═'*55}")
    print(f"  Top 5 Most At-Risk Wards — {city}")
    print(f"{'═'*55}")
    worst = scores_df.head(5)
    for _, row in worst.iterrows():
        bar_len = int(row["readiness_score"] / 2)
        bar     = "█" * bar_len + "░" * (50 - bar_len)
        print(
            f"  {row['ward_id']}  [{bar}] "
            f"Score: {row['readiness_score']:5.1f}  "
            f"P(flood)={row['flood_probability']:.3f}  "
            f"[{row['risk_label']}]"
        )

    print(f"\n  Full results → data/readiness_scores_{city_key}.csv")
    print(f"  Model saved  → ml/models/xgb_readiness.pkl")
    print(f"{'═'*55}\n")
