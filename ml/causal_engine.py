"""
causal_engine.py
================
FloodIQ — DoWhy-based Causal Inference Engine.

Encodes domain-expert flood causality as a DAG and uses DoWhy to
estimate the Average Treatment Effect (ATE) of drain-blockage removal
on flood probability.  Supports counterfactual "what-if" queries at
the individual-ward level.

DAG (hardcoded domain knowledge):
    rainfall       ──→ accumulation
    drain_blockage ──→ accumulation
    sink_points    ──→ accumulation
    accumulation   ──→ overflow
    drain_blockage ──→ overflow
    overflow       ──→ flood

Public API
----------
prepare_causal_features(df)                         -> pd.DataFrame
build_causal_model(features_df)                     -> (CausalModel, estimand, estimate)
predict_flood_prob(features_row, ate, baseline)     -> float
counterfactual_query(ward_data_row, intervention_dict, ate, baseline) -> dict
rank_drain_interventions(ward_data_row, drain_list, ate, baseline)    -> list[dict]

Usage
-----
    python -m ml.causal_engine              # builds Mumbai model + counterfactual demo
    python -m ml.causal_engine Chennai
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# ---------------------------------------------------------------------------
# Causal DAG — GML format (avoids pydot dependency issues)
# ---------------------------------------------------------------------------
FLOOD_DAG = """
graph [
  directed 1
  node [ id "rainfall"       label "rainfall" ]
  node [ id "drain_blockage" label "drain_blockage" ]
  node [ id "sink_points"    label "sink_points" ]
  node [ id "accumulation"   label "accumulation" ]
  node [ id "overflow"       label "overflow" ]
  node [ id "flood"          label "flood" ]

  edge [ source "rainfall"       target "accumulation" ]
  edge [ source "drain_blockage" target "accumulation" ]
  edge [ source "sink_points"    target "accumulation" ]
  edge [ source "accumulation"   target "overflow" ]
  edge [ source "drain_blockage" target "overflow" ]
  edge [ source "overflow"       target "flood" ]
]
"""

# Weights for deriving the synthetic `accumulation` intermediate variable.
# Encode domain intuition: rainfall is the dominant cause, blocked drains
# amplify it, and low-lying terrain (sink points) provides a baseline.
_W_RAINFALL       = 0.45
_W_DRAIN_BLOCKAGE = 0.35
_W_SINK_POINTS    = 0.20
_OVERFLOW_THRESH  = 0.55       # accumulation above this → overflow = 1
_NOISE_SCALE      = 0.04       # Gaussian noise for accumulation


# ===========================================================================
# 1. prepare_causal_features
# ===========================================================================

def prepare_causal_features(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Map feature-store columns to DAG node names and engineer the
    synthetic intermediate variables (accumulation, overflow).

    Parameters
    ----------
    df   : Raw feature-store DataFrame (from build_feature_store).
    seed : RNG seed for the small Gaussian noise on accumulation.

    Returns
    -------
    pd.DataFrame with columns:
        ward_id, rainfall, drain_blockage, sink_points,
        accumulation, overflow, flood
    All continuous columns are min-max scaled to [0, 1].
    """
    rng = np.random.default_rng(seed)
    out = pd.DataFrame()

    # ── ward_id (passthrough) ──────────────────────────────────────────────
    if "ward_id" in df.columns:
        out["ward_id"] = df["ward_id"].values

    # ── rainfall (scaled 0–1) ──────────────────────────────────────────────
    rain_col = _first_available(df, ["avg_rainfall_mm_per_monsoon", "rainfall"])
    rain = df[rain_col].fillna(df[rain_col].median()).values.astype(float)
    out["rainfall"] = _minmax(rain)

    # ── drain_blockage (already 0–1 in most cases) ────────────────────────
    block_col = _first_available(df, ["unresolved_ratio", "unresolved_complaint_ratio", "drain_blockage"])
    blockage = df[block_col].fillna(0.0).values.astype(float)
    out["drain_blockage"] = np.clip(blockage, 0.0, 1.0)

    # ── sink_points (scaled 0–1) ──────────────────────────────────────────
    sink_col = _first_available(df, ["low_lying_sink_count", "drain_sink_point_count", "sink_points"])
    sinks = df[sink_col].fillna(df[sink_col].median()).values.astype(float)
    out["sink_points"] = _minmax(sinks)

    # ── accumulation (synthetic weighted sum + noise) ─────────────────────
    noise = rng.normal(0, _NOISE_SCALE, size=len(df))
    accumulation = (
        _W_RAINFALL       * out["rainfall"].values
        + _W_DRAIN_BLOCKAGE * out["drain_blockage"].values
        + _W_SINK_POINTS    * out["sink_points"].values
        + noise
    )
    out["accumulation"] = np.clip(accumulation, 0.0, 1.0)

    # ── overflow (binary: accumulation > threshold) ───────────────────────
    out["overflow"] = (out["accumulation"] > _OVERFLOW_THRESH).astype(int)

    # ── flood (binary label) ──────────────────────────────────────────────
    if "flooded_this_monsoon" in df.columns:
        out["flood"] = df["flooded_this_monsoon"].astype(int).values
    elif "flood_frequency" in df.columns:
        out["flood"] = (df["flood_frequency"] > 0.25).astype(int).values
    elif "flood_risk_proxy" in df.columns:
        out["flood"] = (df["flood_risk_proxy"] > 0.50).astype(int).values
    else:
        logger.warning("[causal] ⚠ No flood label found — using overflow as proxy.")
        out["flood"] = out["overflow"].values

    logger.info(
        f"[causal] Prepared {len(out)} rows | "
        f"flood_rate={out['flood'].mean():.2%} | "
        f"overflow_rate={out['overflow'].mean():.2%}"
    )
    return out


# ===========================================================================
# 2. build_causal_model
# ===========================================================================

def build_causal_model(
    features_df: pd.DataFrame,
    treatment: str = "drain_blockage",
    outcome: str = "flood",
) -> Tuple[Any, Any, Any]:
    """
    Build and estimate a DoWhy causal model.

    Parameters
    ----------
    features_df : Raw feature-store DataFrame (pre-prepare_causal_features
                  is called internally).
    treatment   : DAG node to treat as the intervention variable.
    outcome     : DAG node to treat as the outcome.

    Returns
    -------
    (model, identified_estimand, estimate)
        model    : dowhy.CausalModel
        estimand : identified causal estimand
        estimate : estimated ATE with confidence intervals
    """
    from dowhy import CausalModel

    causal_df = prepare_causal_features(features_df)
    # Drop ward_id for DoWhy — it only needs numeric columns
    analysis_cols = ["rainfall", "drain_blockage", "sink_points",
                     "accumulation", "overflow", "flood"]
    data = causal_df[analysis_cols].copy()

    logger.info(f"[causal] Building DoWhy model: treatment='{treatment}', outcome='{outcome}'")
    logger.info(f"[causal] Data shape: {data.shape}, columns: {list(data.columns)}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            graph=FLOOD_DAG,
        )

        # Identify
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        logger.info(f"[causal] Identified estimand:\n{estimand}")

        # Estimate
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.linear_regression",
            confidence_intervals=True,
        )

    ate = estimate.value
    logger.info(f"[causal] ✓ ATE of '{treatment}' on '{outcome}': {ate:.4f}")

    return model, estimand, estimate


# ===========================================================================
# 3. predict_flood_prob
# ===========================================================================

def predict_flood_prob(
    features_row: pd.Series | dict,
    ate: float,
    baseline: float = -1.0,
) -> float:
    """
    Predict the flood probability for a single ward using a logistic
    function parameterised by the causal ATE.

    P(flood) = σ(baseline + ATE × drain_blockage)
    where σ(z) = 1 / (1 + exp(-z))

    Parameters
    ----------
    features_row : dict or pd.Series with at least 'drain_blockage' key.
    ate          : Average Treatment Effect from build_causal_model().
    baseline     : Logistic intercept (default -1.0, calibrated so that
                   P(flood) ≈ 0.27 when drain_blockage = 0).

    Returns
    -------
    float in [0, 1] — estimated probability of flooding.
    """
    if isinstance(features_row, pd.Series):
        features_row = features_row.to_dict()

    blockage = float(features_row.get("drain_blockage", features_row.get("unresolved_ratio", 0.0)))
    z = baseline + ate * blockage
    prob = 1.0 / (1.0 + np.exp(-z))
    return round(float(prob), 4)


# ===========================================================================
# 4. counterfactual_query
# ===========================================================================

def counterfactual_query(
    ward_data_row: pd.Series | dict,
    intervention_dict: Dict[str, Any],
    ate: float,
    baseline: float = -1.0,
) -> Dict[str, Any]:
    """
    Answer: "What if we fix drain X (set blockage → 0)?"

    Parameters
    ----------
    ward_data_row     : Ward's current feature vector (dict or Series).
    intervention_dict : {'drain_id': '<id>', 'new_blockage_value': <float>}
    ate               : ATE from build_causal_model().
    baseline          : Logistic intercept.

    Returns
    -------
    dict with keys:
        drain_id, risk_before, risk_after, risk_reduction_pct, message
    """
    if isinstance(ward_data_row, pd.Series):
        ward_data_row = ward_data_row.to_dict()

    drain_id          = intervention_dict.get("drain_id", "unknown")
    new_blockage      = float(intervention_dict.get("new_blockage_value", 0.0))

    # ----- Risk BEFORE intervention -----
    risk_before = predict_flood_prob(ward_data_row, ate=ate, baseline=baseline)

    # ----- Risk AFTER intervention -----
    modified = dict(ward_data_row)
    modified["drain_blockage"]  = new_blockage
    modified["unresolved_ratio"] = new_blockage     # alias
    risk_after = predict_flood_prob(modified, ate=ate, baseline=baseline)

    # ----- Reduction -----
    if risk_before > 0:
        reduction_pct = round((risk_before - risk_after) / risk_before * 100, 2)
    else:
        reduction_pct = 0.0

    message = (
        f"Drain {drain_id}: fixing blockage reduces flood risk from "
        f"{risk_before:.1%} → {risk_after:.1%}  "
        f"(↓ {reduction_pct:.1f}% reduction)"
    )

    return {
        "drain_id":           drain_id,
        "risk_before":        risk_before,
        "risk_after":         risk_after,
        "risk_reduction_pct": reduction_pct,
        "message":            message,
    }


# ===========================================================================
# 5. rank_drain_interventions
# ===========================================================================

def rank_drain_interventions(
    ward_data_row: pd.Series | dict,
    drain_list: List[Dict[str, Any]],
    ate: float,
    baseline: float = -1.0,
) -> List[Dict[str, Any]]:
    """
    Run counterfactual_query for each drain and return sorted results.

    Parameters
    ----------
    ward_data_row : Ward's current feature vector.
    drain_list    : List of intervention dicts, each with
                    'drain_id' and 'new_blockage_value'.
    ate           : ATE from the causal model.
    baseline      : Logistic intercept.

    Returns
    -------
    List of counterfactual result dicts, sorted by risk_reduction_pct
    descending (most impactful drain first).
    """
    results = []
    for intervention in drain_list:
        result = counterfactual_query(
            ward_data_row, intervention, ate=ate, baseline=baseline,
        )
        results.append(result)

    results.sort(key=lambda r: r["risk_reduction_pct"], reverse=True)
    return results


# ===========================================================================
# Helpers
# ===========================================================================

def _first_available(df: pd.DataFrame, candidates: List[str]) -> str:
    """Return the first column name from candidates that exists in df."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in DataFrame columns: {list(df.columns)}")


def _minmax(arr: np.ndarray) -> np.ndarray:
    """Min-max scale an array to [0, 1]. Returns zeros if constant."""
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    city = sys.argv[1] if len(sys.argv) > 1 else "Mumbai"
    city_key = city.lower()

    parquet_path = DATA_DIR / f"feature_store_{city_key}.parquet"
    if not parquet_path.exists():
        print(f"[ERROR] Feature store not found: {parquet_path}")
        print("        Run:  python -m ingestion.fetch_data  first.")
        sys.exit(1)

    print(f"\n{'═'*60}")
    print(f"  FloodIQ — Causal Engine  |  City: {city}")
    print(f"{'═'*60}")

    features_df = pd.read_parquet(parquet_path)
    print(f"  Loaded feature store: {features_df.shape}")

    # ── Prepare causal features ────────────────────────────────────────────
    causal_df = prepare_causal_features(features_df)
    print(f"\n  Causal DataFrame columns: {list(causal_df.columns)}")
    print(f"  Flood rate: {causal_df['flood'].mean():.2%}")
    print(f"  Overflow rate: {causal_df['overflow'].mean():.2%}")

    # ── Build causal model ─────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Building DoWhy causal model...")
    print(f"{'─'*60}")
    model, estimand, estimate = build_causal_model(features_df)
    ate = estimate.value
    print(f"\n  ATE (drain_blockage → flood): {ate:.4f}")

    # ── Counterfactual demo ────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Counterfactual: ward W01, drain_47B")
    print(f"{'─'*60}")

    # Get the first ward's causal features
    ward_row = causal_df[causal_df["ward_id"] == "W01"].iloc[0]
    print(f"  Ward W01 current drain_blockage: {ward_row['drain_blockage']:.3f}")

    intervention = {"drain_id": "drain_47B", "new_blockage_value": 0}
    result = counterfactual_query(ward_row, intervention, ate=ate)

    print(f"\n  ╔══════════════════════════════════════════════════════╗")
    print(f"  ║  {result['message']}")
    print(f"  ╚══════════════════════════════════════════════════════╝")

    # ── Rank multiple drains ───────────────────────────────────────────────
    drains = [
        {"drain_id": "drain_47B", "new_blockage_value": 0.0},
        {"drain_id": "drain_12A", "new_blockage_value": 0.1},
        {"drain_id": "drain_98C", "new_blockage_value": 0.2},
        {"drain_id": "drain_03D", "new_blockage_value": 0.05},
    ]
    print(f"\n{'─'*60}")
    print("  Ranked drain interventions for W01")
    print(f"{'─'*60}")
    ranked = rank_drain_interventions(ward_row, drains, ate=ate)
    for i, r in enumerate(ranked, 1):
        print(
            f"  {i}. {r['drain_id']:>12}  "
            f"risk: {r['risk_before']:.1%} → {r['risk_after']:.1%}  "
            f"(↓ {r['risk_reduction_pct']:.1f}%)"
        )

    print(f"\n{'═'*60}\n")
