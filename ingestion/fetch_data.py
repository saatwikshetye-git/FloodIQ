"""
fetch_data.py
-------------
Handles ingestion of flood-related data from external sources:
  - IMD (India Meteorological Department) rainfall API
  - Bhuvan (ISRO geospatial portal) for ward/administrative boundaries
  - NDMA flood event records

Usage:
    python -m ingestion.fetch_data
"""

import os
import logging
from pathlib import Path

import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMD_API_KEY = os.getenv("IMD_API_KEY")
BHUVAN_TOKEN = os.getenv("BHUVAN_TOKEN")

CITIES = {
    "mumbai": os.getenv("MUMBAI_BBOX", "18.87,72.77,19.27,73.00"),
    "chennai": os.getenv("CHENNAI_BBOX", "12.90,80.10,13.23,80.33"),
    "bengaluru": os.getenv("BENGALURU_BBOX", "12.83,77.46,13.14,77.78"),
}

RAW_DIR = Path("data/raw")
WARDS_DIR = Path("data/wards")
NDMA_DIR = Path("data/ndma")


def fetch_imd_rainfall(city: str, bbox: str) -> pd.DataFrame:
    """Fetch rainfall data from IMD API for a given bounding box."""
    logger.info(f"Fetching IMD rainfall data for {city} (bbox={bbox})")
    # TODO: Replace with real IMD API endpoint and auth
    # Example placeholder structure
    params = {
        "bbox": bbox,
        "api_key": IMD_API_KEY,
        "format": "json",
    }
    # response = requests.get("https://imdapi.mausam.imd.gov.in/rainfall", params=params)
    # response.raise_for_status()
    # return pd.DataFrame(response.json()["data"])
    logger.warning("IMD API not yet configured — returning empty DataFrame.")
    return pd.DataFrame(columns=["date", "station_id", "rainfall_mm", "city"])


def fetch_bhuvan_wards(city: str, bbox: str) -> dict:
    """Fetch ward/administrative boundaries from Bhuvan WFS."""
    logger.info(f"Fetching Bhuvan ward boundaries for {city}")
    # TODO: Replace with real Bhuvan WFS endpoint
    headers = {"Authorization": f"Bearer {BHUVAN_TOKEN}"}
    # response = requests.get("https://bhuvan-app1.nrsc.gov.in/bhuvan/wfs", headers=headers, ...)
    logger.warning("Bhuvan API not yet configured — returning empty GeoJSON stub.")
    return {"type": "FeatureCollection", "features": []}


def fetch_ndma_flood_events() -> pd.DataFrame:
    """Fetch NDMA historical flood event data."""
    logger.info("Fetching NDMA flood event records")
    # TODO: Replace with real NDMA data source / open-data portal
    logger.warning("NDMA source not yet configured — returning empty DataFrame.")
    return pd.DataFrame(columns=["event_id", "date", "district", "severity", "affected_pop"])


def run_ingestion():
    """Orchestrate all data fetching and persist raw outputs."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    WARDS_DIR.mkdir(parents=True, exist_ok=True)
    NDMA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Rainfall ---
    all_rainfall = []
    for city, bbox in CITIES.items():
        df = fetch_imd_rainfall(city, bbox)
        df["city"] = city
        all_rainfall.append(df)
    rainfall_df = pd.concat(all_rainfall, ignore_index=True)
    out_path = RAW_DIR / "rainfall.parquet"
    rainfall_df.to_parquet(out_path, index=False)
    logger.info(f"Saved rainfall data → {out_path}")

    # --- Ward boundaries ---
    import json
    for city, bbox in CITIES.items():
        geojson = fetch_bhuvan_wards(city, bbox)
        out_path = WARDS_DIR / f"{city}_wards.geojson"
        with open(out_path, "w") as f:
            json.dump(geojson, f, indent=2)
        logger.info(f"Saved ward boundaries → {out_path}")

    # --- NDMA flood events ---
    ndma_df = fetch_ndma_flood_events()
    out_path = NDMA_DIR / "flood_events.parquet"
    ndma_df.to_parquet(out_path, index=False)
    logger.info(f"Saved NDMA flood events → {out_path}")

    logger.info("Ingestion complete.")


if __name__ == "__main__":
    run_ingestion()
