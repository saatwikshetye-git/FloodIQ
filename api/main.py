"""
main.py — FloodIQ FastAPI Backend
===================================
Thin REST API that delegates all heavy logic to ml/ modules.

Endpoints
---------
GET  /health                → service health + model status
GET  /wards                 → all wards with scores
GET  /wards/{ward_id}       → single ward detail with sub-scores
POST /counterfactual        → causal what-if query for a drain
POST /budget-optimizer      → greedy knapsack budget plan
GET  /report/{ward_id}      → downloadable PDF report

Startup
-------
Loads model, feature store, readiness scores, and builds causal model
once via the FastAPI lifespan event. Everything is cached in app.state.
"""

from __future__ import annotations

import io
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths (relative to repo root — Uvicorn is launched from there)
# ---------------------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent.parent
MODEL_PATH  = BASE_DIR / "ml" / "models" / "xgb_readiness.pkl"
FEATURE_PATH = BASE_DIR / "data" / "feature_store_mumbai.parquet"
SCORES_PATH  = BASE_DIR / "data" / "readiness_scores_mumbai.csv"


# ===========================================================================
# Lifespan — one-time startup loader
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all heavy resources once at startup, store in app.state."""
    logger.info("═══ FloodIQ API — startup ═══")

    # ── 1. XGBoost model ──────────────────────────────────────────────────
    if MODEL_PATH.exists():
        payload = joblib.load(MODEL_PATH)
        app.state.model = payload["model"]
        app.state.model_loaded = True
        logger.info(f"✓ Readiness model loaded from {MODEL_PATH}")
    else:
        app.state.model = None
        app.state.model_loaded = False
        logger.warning(f"⚠ Model not found at {MODEL_PATH}")

    # ── 2. Feature store ──────────────────────────────────────────────────
    if FEATURE_PATH.exists():
        app.state.features_df = pd.read_parquet(FEATURE_PATH)
        logger.info(f"✓ Feature store loaded: {app.state.features_df.shape}")
    else:
        app.state.features_df = pd.DataFrame()
        logger.warning(f"⚠ Feature store not found at {FEATURE_PATH}")

    # ── 3. Readiness scores ───────────────────────────────────────────────
    if SCORES_PATH.exists():
        app.state.scores_df = pd.read_csv(SCORES_PATH)
        logger.info(f"✓ Readiness scores loaded: {app.state.scores_df.shape}")
    else:
        app.state.scores_df = pd.DataFrame()
        logger.warning(f"⚠ Readiness scores not found at {SCORES_PATH}")

    # ── 4. Causal model (slow — ~45s bootstrap) ──────────────────────────
    if not app.state.features_df.empty:
        logger.info("Building causal model (this takes ~45s)...")
        try:
            from ml.causal_engine import build_causal_model, prepare_causal_features
            model, estimand, estimate = build_causal_model(app.state.features_df)
            app.state.causal_model   = model
            app.state.estimand       = estimand
            app.state.ate            = estimate.value
            app.state.causal_df      = prepare_causal_features(app.state.features_df)
            app.state.causal_loaded  = True
            logger.info(f"✓ Causal model ready — ATE = {app.state.ate:.4f}")
        except Exception as e:
            logger.exception("Causal model build failed")
            app.state.causal_model  = None
            app.state.estimand      = None
            app.state.ate           = None
            app.state.causal_df     = pd.DataFrame()
            app.state.causal_loaded = False
    else:
        app.state.causal_model  = None
        app.state.estimand      = None
        app.state.ate           = None
        app.state.causal_df     = pd.DataFrame()
        app.state.causal_loaded = False

    logger.info("═══ FloodIQ API — ready ═══")
    yield
    logger.info("═══ FloodIQ API — shutdown ═══")


# ===========================================================================
# App
# ===========================================================================

app = FastAPI(
    title="FloodIQ API",
    description="AI-driven flood readiness & intervention intelligence for Indian cities.",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===========================================================================
# Pydantic request schemas
# ===========================================================================

class CounterfactualRequest(BaseModel):
    ward_id: str = Field(..., description="Ward identifier, e.g. 'W01'")
    drain_id: str = Field(..., description="Drain identifier, e.g. 'drain_47B'")
    action: str = Field(
        default="clear",
        description="Intervention action: 'clear' sets blockage to 0, or a float [0-1].",
    )


class BudgetOptimizerRequest(BaseModel):
    ward_id: str = Field(..., description="Ward identifier")
    budget_inr: float = Field(..., gt=0, description="Available budget in INR")


# ===========================================================================
# Helpers
# ===========================================================================

def _get_ward_row(df: pd.DataFrame, ward_id: str) -> pd.Series:
    """Lookup a ward by id, raise 404 if missing."""
    match = df[df["ward_id"] == ward_id]
    if match.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ward '{ward_id}' not found. Available: {sorted(df['ward_id'].unique().tolist())}",
        )
    return match.iloc[0]


def _norm_0_100(series: pd.Series) -> float:
    """Min-max scale a value from a series to 0–100."""
    lo, hi = series.min(), series.max()
    return 0.0 if hi - lo < 1e-12 else 100.0


def _compute_sub_scores(ward: pd.Series, features_df: pd.DataFrame) -> Dict[str, float]:
    """
    Derive normalised sub-scores for a ward (each 0–100, higher = better).
    """
    def _norm(col: str, value: float, invert: bool = False) -> float:
        if col not in features_df.columns:
            return 50.0
        lo = features_df[col].min()
        hi = features_df[col].max()
        if hi - lo < 1e-12:
            return 50.0
        raw = (value - lo) / (hi - lo)
        return round((1.0 - raw if invert else raw) * 100, 2)

    drain_score = _norm(
        "low_lying_sink_count",
        ward.get("low_lying_sink_count", 0),
        invert=True,   # fewer sinks = better drainage
    )
    terrain_score = _norm(
        "avg_elevation_m",
        ward.get("avg_elevation_m", 0),
        invert=False,  # higher elevation = safer
    )
    population_score = _norm(
        "population",
        ward.get("population", 0),
        invert=True,   # lower density = easier to manage
    )
    response_score = _norm(
        "avg_resolution_days",
        ward.get("avg_resolution_days", 0),
        invert=True,   # faster resolution = better
    )

    return {
        "drain_score":      drain_score,
        "terrain_score":    terrain_score,
        "population_score": population_score,
        "response_score":   response_score,
    }


# ===========================================================================
# Endpoints
# ===========================================================================

# ── Health ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check(request: Request):
    """Service health + model/data status."""
    return {
        "status":         "ok",
        "model_loaded":   request.app.state.model_loaded,
        "causal_loaded":  request.app.state.causal_loaded,
        "wards_count":    len(request.app.state.scores_df),
        "version":        "0.2.0",
    }


# ── Ward list ─────────────────────────────────────────────────────────────

@app.get("/wards", tags=["Wards"])
def list_wards(request: Request):
    """
    Return all wards with ward_id, readiness_score, risk_label, population.
    """
    scores_df   = request.app.state.scores_df
    features_df = request.app.state.features_df

    if scores_df.empty:
        raise HTTPException(status_code=503, detail="No readiness scores loaded.")

    # Merge population from feature store if available
    out = scores_df[["ward_id", "readiness_score", "risk_label"]].copy()
    if not features_df.empty and "population" in features_df.columns:
        pop = features_df[["ward_id", "population"]].copy()
        out = out.merge(pop, on="ward_id", how="left")
    else:
        out["population"] = None

    return {"wards": out.to_dict(orient="records")}


# ── Single ward detail ────────────────────────────────────────────────────

@app.get("/wards/{ward_id}", tags=["Wards"])
def get_ward(ward_id: str, request: Request):
    """
    Full detail for a single ward, including readiness sub-scores.
    """
    scores_df   = request.app.state.scores_df
    features_df = request.app.state.features_df

    if scores_df.empty:
        raise HTTPException(status_code=503, detail="No readiness scores loaded.")

    score_row   = _get_ward_row(scores_df, ward_id)
    feature_row = _get_ward_row(features_df, ward_id) if not features_df.empty else pd.Series()
    sub_scores  = _compute_sub_scores(feature_row, features_df) if not feature_row.empty else {}

    result: Dict[str, Any] = {
        "ward_id":           ward_id,
        "readiness_score":   float(score_row.get("readiness_score", 0)),
        "flood_probability": float(score_row.get("flood_probability", 0)),
        "risk_label":        score_row.get("risk_label", "UNKNOWN"),
        "sub_scores":        sub_scores,
    }

    # Include raw feature values if available
    if not feature_row.empty:
        raw_keys = [
            "population", "avg_rainfall_mm_per_monsoon", "max_3day_rainfall_mm",
            "low_lying_sink_count", "avg_elevation_m", "complaint_count",
            "avg_resolution_days", "unresolved_ratio", "flood_frequency",
            "total_flood_years",
        ]
        result["features"] = {
            k: _safe_val(feature_row.get(k)) for k in raw_keys if k in feature_row.index
        }

    return result


# ── Counterfactual ─────────────────────────────────────────────────────────

@app.post("/counterfactual", tags=["Causal"])
def counterfactual(body: CounterfactualRequest, request: Request):
    """
    Causal what-if: "What if we fix this drain?"

    Uses the pre-built causal model's ATE — no re-estimation per request.
    """
    if not request.app.state.causal_loaded:
        raise HTTPException(status_code=503, detail="Causal model not loaded.")

    causal_df = request.app.state.causal_df
    ate       = request.app.state.ate

    ward_row = _get_ward_row(causal_df, body.ward_id)

    # Parse action: "clear" → 0, or float value
    try:
        new_blockage = 0.0 if body.action.lower() == "clear" else float(body.action)
    except ValueError:
        new_blockage = 0.0

    from ml.causal_engine import counterfactual_query

    result = counterfactual_query(
        ward_data_row=ward_row,
        intervention_dict={"drain_id": body.drain_id, "new_blockage_value": new_blockage},
        ate=ate,
    )
    return result


# ── Budget optimizer ───────────────────────────────────────────────────────

@app.post("/budget-optimizer", tags=["ROI"])
def budget_optimizer(body: BudgetOptimizerRequest, request: Request):
    """
    Generate mock drain interventions for a ward, compute ROI for each,
    then run greedy knapsack budget allocation.
    """
    features_df = request.app.state.features_df
    if features_df.empty:
        raise HTTPException(status_code=503, detail="Feature store not loaded.")

    # Validate ward exists
    _get_ward_row(features_df, body.ward_id)

    from ml.roi_calculator import generate_mock_interventions, compute_roi, optimize_budget

    # Default ward economic exposure (Crore INR)
    ward_exposure_crore = 25.0

    interventions = generate_mock_interventions(body.ward_id, n=8)
    with_roi = [compute_roi(iv, ward_exposure_crore) for iv in interventions]
    plan = optimize_budget(with_roi, body.budget_inr)

    return plan


# ── PDF report ─────────────────────────────────────────────────────────────

@app.get("/report/{ward_id}", tags=["Reports"])
def download_report(ward_id: str, request: Request):
    """
    Generate and stream a PDF readiness report for a single ward.
    """
    scores_df = request.app.state.scores_df
    if scores_df.empty:
        raise HTTPException(status_code=503, detail="No readiness scores loaded.")

    # Validate ward exists
    _get_ward_row(scores_df, ward_id)

    ward_df = scores_df[scores_df["ward_id"] == ward_id].copy()

    from reports.pdf_generator import generate_report

    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / f"floodiq_{ward_id}.pdf"
        generate_report(city="Mumbai", ward_df=ward_df, output_path=out_path)
        pdf_bytes = out_path.read_bytes()

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=FloodIQ_{ward_id}_report.pdf"},
    )


# ===========================================================================
# Utility
# ===========================================================================

def _safe_val(v: Any) -> Any:
    """Convert numpy types to native Python for JSON serialisation."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    if pd.isna(v):
        return None
    return v


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
