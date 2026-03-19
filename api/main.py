"""
main.py — FloodIQ FastAPI Backend
----------------------------------
Exposes REST endpoints for:
  - /readiness    : Ward-level flood readiness scores
  - /causal       : Causal ATE estimation for a specific intervention
  - /roi          : ROI analysis for mitigation interventions
  - /ingest       : Trigger data ingestion pipeline
  - /health       : Service health check
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml.readiness_score import predict as predict_readiness
from ml.causal_engine import estimate_ate, rank_interventions
from ml.roi_calculator import rank_by_roi, budget_optimizer
from ingestion.fetch_data import run_ingestion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FloodIQ API",
    description="AI-driven flood readiness and intervention intelligence for Indian cities.",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("data/raw")


# ── Pydantic schemas ─────────────────────────────────────────────────────────

class WardFeatures(BaseModel):
    ward_id: str
    drainage_coverage_pct: float = Field(..., ge=0, le=100)
    pump_count: int = Field(..., ge=0)
    early_warning_lag_hrs: float = Field(..., ge=0)
    historical_flood_freq: float = Field(..., ge=0)
    avg_rainfall_mm: float = Field(..., ge=0)
    population_density: float = Field(..., ge=0)
    low_lying_area_pct: float = Field(..., ge=0, le=100)


class ReadinessRequest(BaseModel):
    wards: List[WardFeatures]


class CausalRequest(BaseModel):
    city: str
    treatment: str = Field(..., description="Intervention variable, e.g. 'pump_count'")
    outcome: str = "flood_severity"


class BudgetRequest(BaseModel):
    city: str
    total_budget_cr: float = Field(..., gt=0, description="Total budget in INR Crore")


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    """Returns service health status."""
    return {"status": "ok", "service": "FloodIQ API", "version": "0.1.0"}


@app.post("/readiness", tags=["Readiness"])
def get_readiness_scores(request: ReadinessRequest):
    """
    Compute Flood Readiness Scores (0–100) for a list of wards.
    Higher score = better prepared.
    """
    try:
        df = pd.DataFrame([w.dict() for w in request.wards])
        scores = predict_readiness(df)
        df["readiness_score"] = scores.values
        return {
            "wards": df[["ward_id", "readiness_score"]].to_dict(orient="records")
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Readiness prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/causal", tags=["Causal"])
def causal_ate(request: CausalRequest):
    """
    Estimate the Average Treatment Effect (ATE) of an intervention on flood severity.
    """
    parquet_path = DATA_DIR / f"{request.city.lower()}_features.parquet"
    if not parquet_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No feature data found for city '{request.city}'. Run /ingest first."
        )
    df = pd.read_parquet(parquet_path)
    try:
        result = estimate_ate(df, treatment=request.treatment, outcome=request.outcome)
    except Exception as e:
        logger.exception("Causal estimation failed")
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.post("/roi", tags=["ROI"])
def get_roi(request: BudgetRequest):
    """
    Rank interventions by ROI and run budget optimizer for a given city.
    """
    parquet_path = DATA_DIR / f"{request.city.lower()}_features.parquet"
    if not parquet_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No feature data found for city '{request.city}'. Run /ingest first."
        )
    df = pd.read_parquet(parquet_path)
    try:
        rankings = rank_interventions(df)
        intervention_ates = rankings.to_dict(orient="records")
        roi_df = rank_by_roi(intervention_ates)
        budget_df = budget_optimizer(intervention_ates, total_budget_cr=request.total_budget_cr)
    except Exception as e:
        logger.exception("ROI calculation failed")
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "roi_ranking": roi_df.to_dict(orient="records"),
        "budget_allocation": budget_df.to_dict(orient="records"),
    }


@app.post("/ingest", tags=["Data"])
def trigger_ingestion(background_tasks: BackgroundTasks):
    """
    Trigger the data ingestion pipeline in the background.
    Fetches rainfall, ward boundaries, and NDMA flood events.
    """
    background_tasks.add_task(run_ingestion)
    return {"message": "Ingestion pipeline started in the background."}


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
