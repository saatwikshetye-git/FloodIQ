"""
fetch_data.py
=============
FloodIQ data ingestion module.

Public API
----------
fetch_imd_rainfall(city, date_range)      -> pd.DataFrame
fetch_dem_terrain(city)                   -> gpd.GeoDataFrame
fetch_ward_boundaries(city)               -> gpd.GeoDataFrame
fetch_municipal_complaints(city, date_range) -> pd.DataFrame
fetch_ndma_flood_events(city)             -> pd.DataFrame
build_feature_store(city)                 -> pd.DataFrame  (also saves parquet)

All functions fall back to REALISTIC SYNTHETIC DATA when a source file is
missing, so the pipeline never crashes in a fresh environment.

Usage
-----
    python -m ingestion.fetch_data          # builds Mumbai feature store
    python -m ingestion.fetch_data Chennai  # builds Chennai feature store
"""

from __future__ import annotations

import calendar
import logging
import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import Point, Polygon

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
BASE_DIR  = Path(__file__).resolve().parent.parent  # repo root
RAW_DIR   = BASE_DIR / "data" / "raw"
WARDS_DIR = BASE_DIR / "data" / "wards"
NDMA_DIR  = BASE_DIR / "data" / "ndma"

for _d in (RAW_DIR, WARDS_DIR, NDMA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# City bounding boxes  (lat_min, lon_min, lat_max, lon_max)
# ---------------------------------------------------------------------------
CITY_BBOX: dict[str, Tuple[float, float, float, float]] = {
    "mumbai":    (18.87, 72.77, 19.27, 73.00),
    "chennai":   (12.90, 80.10, 13.23, 80.33),
    "bengaluru": (12.83, 77.46, 13.14, 77.78),
}

# City centre coordinates for NASA POWER API
CITY_COORDS: dict[str, dict[str, float]] = {
    "mumbai":    {"lat": 19.076, "lon": 72.877},
    "chennai":   {"lat": 13.082, "lon": 80.270},
    "bengaluru": {"lat": 12.971, "lon": 77.594},
}

N_WARDS  = 24    # synthetic ward count when no GeoJSON is available
RNG_SEED = 42    # deterministic synthetic data


def _rng(city: str) -> np.random.Generator:
    """Return a seeded RNG so synthetic data is reproducible per city."""
    seed = RNG_SEED + sum(ord(c) for c in city.lower())
    return np.random.default_rng(seed)


def _bbox(city: str) -> Tuple[float, float, float, float]:
    key = city.lower()
    if key not in CITY_BBOX:
        warnings.warn(
            f"City '{city}' not in CITY_BBOX — using Mumbai bbox as fallback.",
            stacklevel=3,
        )
    return CITY_BBOX.get(key, CITY_BBOX["mumbai"])


# ===========================================================================
# 1. IMD RAINFALL  (with NASA POWER fallback before synthetic)
# ===========================================================================

def _fetch_nasa_power_rainfall(city: str) -> Optional[pd.DataFrame]:
    """
    Fetch monthly rainfall from NASA POWER API (no key needed).
    Returns DataFrame with columns: date, ward_id, rainfall_mm
    where date is the first day of each month and rainfall_mm is the
    monthly total distributed across N_WARDS wards with ±15% variance.
    Returns None on any failure.
    """
    coords = CITY_COORDS.get(city.lower())
    if coords is None:
        logger.warning(f"[rainfall] City '{city}' not in CITY_COORDS — skipping NASA POWER.")
        return None

    lat, lon = coords["lat"], coords["lon"]
    url = (
        "https://power.larc.nasa.gov/api/temporal/monthly/point"
        f"?parameters=PRECTOTCORR&community=RE"
        f"&longitude={lon}&latitude={lat}"
        f"&start=2010&end=2022&format=JSON"
    )

    try:
        logger.info(f"[rainfall] Fetching NASA POWER data for {city} …")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        raw = resp.json()

        monthly_raw = (
            raw.get("properties", {})
               .get("parameter", {})
               .get("PRECTOTCORR")
        )
        if not monthly_raw:
            logger.error("[rainfall] NASA POWER response missing PRECTOTCORR.")
            return None

        # Build city-level monthly totals (mm/day → mm/month)
        records = []
        for yyyymm, value in monthly_raw.items():
            if value == -999:
                value = 0.0
            yr  = int(yyyymm[:4])
            mo  = int(yyyymm[4:6])
            days = calendar.monthrange(yr, mo)[1]
            records.append({
                "date":        pd.Timestamp(year=yr, month=mo, day=1),
                "rainfall_mm": float(value) * days,
            })

        if not records:
            logger.error("[rainfall] No valid records from NASA POWER.")
            return None

        df_city = pd.DataFrame(records).sort_values("date").reset_index(drop=True)

        # Distribute to 24 wards with ±15% ward-level variance
        rng = np.random.default_rng(RNG_SEED)
        ward_factors = rng.uniform(0.85, 1.15, size=N_WARDS)

        ward_dfs = []
        for i in range(N_WARDS):
            df_w = df_city.copy()
            df_w["ward_id"]      = f"W{i+1:02d}"
            df_w["rainfall_mm"]  = df_w["rainfall_mm"] * ward_factors[i]
            ward_dfs.append(df_w)

        df_all = pd.concat(ward_dfs, ignore_index=True)[["date", "ward_id", "rainfall_mm"]]
        logger.info(
            f"[rainfall] NASA POWER success: {len(df_city)} months × {N_WARDS} wards"
        )
        return df_all

    except requests.RequestException as exc:
        logger.error(f"[rainfall] NASA POWER request failed: {exc}")
        return None
    except Exception as exc:
        logger.error(f"[rainfall] Unexpected error from NASA POWER: {exc}")
        return None


def fetch_imd_rainfall(city: str, date_range: Tuple[str, str]) -> pd.DataFrame:
    """
    Load rainfall data and return per-ward monsoon aggregates.

    Priority order:
      1. Cache at data/raw/{city}_rainfall.csv
      2. NASA POWER API (free, no key)
      3. Synthetic fallback

    Returns
    -------
    pd.DataFrame
        Columns: ward_id, avg_rainfall_mm_per_monsoon, max_3day_rainfall_mm
    """
    city_key  = city.lower()
    cache_path = RAW_DIR / f"{city_key}_rainfall.csv"
    start      = pd.Timestamp(date_range[0])
    end        = pd.Timestamp(date_range[1])

    # ── 1. Cache ─────────────────────────────────────────────────────────────
    if cache_path.exists():
        logger.info(f"[rainfall] Loading cache: {cache_path}")
        df = pd.read_csv(cache_path, parse_dates=["date"])
    else:
        # ── 2. NASA POWER ─────────────────────────────────────────────────────
        df = _fetch_nasa_power_rainfall(city_key)
        if df is not None:
            df.to_csv(cache_path, index=False)
            logger.info(f"[rainfall] Cached NASA POWER data → {cache_path}")
        else:
            # ── 3. Synthetic fallback ─────────────────────────────────────────
            logger.warning(
                f"[rainfall] ⚠ NASA POWER failed — generating SYNTHETIC rainfall data."
            )
            df = _synthetic_rainfall(city_key, date_range)

    # Filter to requested date range
    df = df[(df["date"] >= start) & (df["date"] <= end)].copy()

    # ── Per-ward aggregates ──────────────────────────────────────────────────
    daily = (
        df.groupby(["ward_id", "date"])["rainfall_mm"]
        .sum()
        .reset_index()
        .sort_values(["ward_id", "date"])
    )

    avg_rain = (
        daily.groupby("ward_id")["rainfall_mm"]
        .mean()
        .rename("avg_rainfall_mm_per_monsoon")
    )

    def max_3day(grp: pd.DataFrame) -> float:
        return grp["rainfall_mm"].rolling(3, min_periods=1).sum().max()

    max_3d = (
        daily.groupby("ward_id")
        .apply(max_3day, include_groups=False)
        .rename("max_3day_rainfall_mm")
    )

    result = pd.concat([avg_rain, max_3d], axis=1).reset_index()
    logger.info(
        f"[rainfall] {city}: {len(result)} wards | "
        f"avg={result['avg_rainfall_mm_per_monsoon'].mean():.1f} mm/day"
    )
    return result


def _synthetic_rainfall(city: str, date_range: Tuple[str, str]) -> pd.DataFrame:
    """Generate realistic daily monsoon rainfall rows (ward × day)."""
    rng   = _rng(city)
    dates = pd.date_range(date_range[0], date_range[1], freq="D")
    wards = [f"W{i:02d}" for i in range(1, N_WARDS + 1)]

    rows = []
    for ward in wards:
        base = rng.gamma(shape=2.5, scale=8.0, size=len(dates))
        dry  = rng.random(len(dates)) < 0.40
        base[dry] = 0.0
        for d, mm in zip(dates, base):
            rows.append({"date": d, "ward_id": ward, "rainfall_mm": round(float(mm), 2)})

    return pd.DataFrame(rows)


# ===========================================================================
# 2. DEM / TERRAIN (sink points)
# ===========================================================================

def fetch_dem_terrain(city: str) -> gpd.GeoDataFrame:
    """
    Load DEM sink-point CSV and return a GeoDataFrame.

    Source file: data/raw/{city}_sinkpoints.csv
    Expected columns: ward_id, lat, lon, elevation_m

    Returns
    -------
    gpd.GeoDataFrame  (CRS = EPSG:4326)
        Columns: ward_id, lat, lon, elevation_m, geometry
    """
    path = RAW_DIR / f"{city.lower()}_sinkpoints.csv"

    if path.exists():
        logger.info(f"[terrain] Loading {path}")
        df = pd.read_csv(path)
    else:
        logger.warning(
            f"[terrain] ⚠ {path} not found — generating SYNTHETIC DEM sink points."
        )
        df = _synthetic_dem(city)

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    logger.info(f"[terrain] {city}: {len(gdf)} sink points across {gdf['ward_id'].nunique()} wards")
    return gdf


def _synthetic_dem(city: str) -> pd.DataFrame:
    """Generate realistic sink-point records for N_WARDS wards (multiple per ward)."""
    rng = _rng(city)
    lat_min, lon_min, lat_max, lon_max = _bbox(city)
    rows = []
    for i in range(1, N_WARDS + 1):
        ward_id = f"W{i:02d}"
        n_sinks = rng.integers(3, 9)
        lats = rng.uniform(lat_min, lat_max, n_sinks)
        lons = rng.uniform(lon_min, lon_max, n_sinks)
        base_elev = rng.uniform(0.5, 30.0)
        elevs = np.clip(rng.normal(base_elev, 2.0, n_sinks), 0.1, 60.0)
        for lat, lon, elev in zip(lats, lons, elevs):
            rows.append({
                "ward_id":     ward_id,
                "lat":         round(float(lat), 6),
                "lon":         round(float(lon), 6),
                "elevation_m": round(float(elev), 2),
            })
    return pd.DataFrame(rows)


# ===========================================================================
# 3. WARD BOUNDARIES
# ===========================================================================

def fetch_ward_boundaries(city: str) -> gpd.GeoDataFrame:
    """
    Load ward boundary GeoJSON and return a GeoDataFrame.

    Source file: data/wards/{city}_wards.geojson

    Returns
    -------
    gpd.GeoDataFrame (CRS = EPSG:4326)
        Columns: ward_id, population, geometry (Polygon)
    """
    path = WARDS_DIR / f"{city.lower()}_wards.geojson"

    if path.exists():
        logger.info(f"[wards] Loading {path}")
        gdf = gpd.read_file(path)
        for candidate in ("ward_id", "WARD_ID", "WardID", "id"):
            if candidate in gdf.columns:
                gdf = gdf.rename(columns={candidate: "ward_id"})
                break
        if "ward_id" not in gdf.columns:
            gdf["ward_id"] = [f"W{i:02d}" for i in range(1, len(gdf) + 1)]
    else:
        logger.warning(
            f"[wards] ⚠ {path} not found — generating SYNTHETIC ward boundaries."
        )
        gdf = _synthetic_ward_boundaries(city)

    logger.info(f"[wards] {city}: {len(gdf)} wards loaded")
    return gdf


def _fetch_worldpop_population(city: str) -> Optional[dict]:
    """
    Fetch ward-level population estimates from WorldPop REST API.
    Generates 24 ward centroids on a 4×6 grid across the city bbox,
    calls the API for each, and returns a dict mapping ward_id -> population.
    Returns None if all calls fail. Caches to data/raw/{city}_population.csv.
    """
    import time

    cache_path = RAW_DIR / f"{city.lower()}_population.csv"

    # Load from cache if available
    if cache_path.exists():
        logger.info(f"[population] Loading cached WorldPop data: {cache_path}")
        df = pd.read_csv(cache_path)
        return dict(zip(df["ward_id"], df["population"]))

    lat_min, lon_min, lat_max, lon_max = _bbox(city)
    n_rows, n_cols = 4, 6
    dlat = (lat_max - lat_min) / n_rows
    dlon = (lon_max - lon_min) / n_cols

    # Centroid for each grid cell
    centroids = []
    for r in range(n_rows):
        for c in range(n_cols):
            clat = lat_min + (r + 0.5) * dlat
            clon = lon_min + (c + 0.5) * dlon
            centroids.append((clat, clon))

    result = {}
    success_count = 0

    for i, (lat, lon) in enumerate(centroids):
        ward_id = f"W{i+1:02d}"
        url = (
            f"https://api.worldpop.org/v1/wopr/pointestimate"
            f"?iso3=IND&ver=1.0&lat={lat:.4f}&lon={lon:.4f}"
        )
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            male   = data.get("data", {}).get("total_m", 0) or 0
            female = data.get("data", {}).get("total_f", 0) or 0
            total  = int(male + female)
            if total > 0:
                result[ward_id] = total
                success_count += 1
            else:
                result[ward_id] = None
        except Exception as exc:
            logger.warning(f"[population] WorldPop failed for {ward_id} ({lat},{lon}): {exc}")
            result[ward_id] = None

        time.sleep(0.2)  # be polite to the API

    if success_count == 0:
        logger.warning("[population] All WorldPop calls failed — will use synthetic population.")
        return None

    logger.info(f"[population] WorldPop: {success_count}/24 wards fetched successfully.")

    # Cache results
    cache_df = pd.DataFrame([
        {"ward_id": wid, "population": pop}
        for wid, pop in result.items()
    ])
    cache_df.to_csv(cache_path, index=False)
    logger.info(f"[population] Cached → {cache_path}")

    return result


def _synthetic_ward_boundaries(city: str) -> gpd.GeoDataFrame:
    """
    Generate a grid of small rectangular polygons covering the city bbox.
    Attempts to use real WorldPop population estimates; falls back to
    synthetic random values for any ward where the API returned None.
    """
    rng = _rng(city)
    lat_min, lon_min, lat_max, lon_max = _bbox(city)

    n_rows, n_cols = 4, 6
    dlat = (lat_max - lat_min) / n_rows
    dlon = (lon_max - lon_min) / n_cols

    # Try to get real population data
    worldpop = _fetch_worldpop_population(city)
    real_count = 0
    synthetic_count = 0

    rows = []
    idx  = 1
    for r in range(n_rows):
        for c in range(n_cols):
            lat0 = lat_min + r * dlat
            lon0 = lon_min + c * dlon
            poly = Polygon([
                (lon0,        lat0),
                (lon0 + dlon, lat0),
                (lon0 + dlon, lat0 + dlat),
                (lon0,        lat0 + dlat),
            ])
            ward_id = f"W{idx:02d}"

            # Use WorldPop value if available, else synthetic
            if worldpop and worldpop.get(ward_id):
                pop = int(worldpop[ward_id])
                real_count += 1
            else:
                pop = int(rng.integers(20_000, 200_000))
                synthetic_count += 1

            rows.append({"ward_id": ward_id, "population": pop, "geometry": poly})
            idx += 1

    logger.info(
        f"[population] {city}: {real_count} real (WorldPop) + "
        f"{synthetic_count} synthetic population values"
    )
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


# ===========================================================================
# 4. MUNICIPAL COMPLAINTS
# ===========================================================================

def fetch_municipal_complaints(city: str, date_range: Tuple[str, str]) -> pd.DataFrame:
    """
    Load municipal drainage/waterlogging complaints and return per-ward aggregates.

    Source file: data/raw/{city}_complaints.csv
    Expected columns: ward_id, date_filed, date_resolved, type

    Returns
    -------
    pd.DataFrame
        Columns: ward_id, complaint_count, avg_resolution_days, unresolved_ratio
    """
    path = RAW_DIR / f"{city.lower()}_complaints.csv"

    if path.exists():
        logger.info(f"[complaints] Loading {path}")
        df = pd.read_csv(path, parse_dates=["date_filed", "date_resolved"])
    else:
        logger.warning(
            f"[complaints] ⚠ {path} not found — generating SYNTHETIC complaints data."
        )
        df = _synthetic_complaints(city, date_range)

    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df = df[(df["date_filed"] >= start) & (df["date_filed"] <= end)].copy()

    df["resolution_days"] = (df["date_resolved"] - df["date_filed"]).dt.days
    df["unresolved"]      = df["date_resolved"].isna().astype(int)

    agg = df.groupby("ward_id").agg(
        complaint_count     = ("ward_id",         "count"),
        avg_resolution_days = ("resolution_days",  "mean"),
        unresolved_ratio    = ("unresolved",       "mean"),
    ).reset_index()

    agg["avg_resolution_days"] = agg["avg_resolution_days"].round(1)
    agg["unresolved_ratio"]    = agg["unresolved_ratio"].round(3)

    logger.info(
        f"[complaints] {city}: {len(df)} complaints → {len(agg)} ward aggregates"
    )
    return agg


def _synthetic_complaints(city: str, date_range: Tuple[str, str]) -> pd.DataFrame:
    """Generate realistic complaint records over the date range."""
    rng   = _rng(city)
    start = pd.Timestamp(date_range[0])
    end   = pd.Timestamp(date_range[1])
    span  = (end - start).days or 1

    wards = [f"W{i:02d}" for i in range(1, N_WARDS + 1)]
    complaint_types = [
        "waterlogging", "blocked_drain", "broken_pump",
        "overflowing_nullah", "road_flooding",
    ]
    rows = []
    for ward in wards:
        n = int(rng.integers(30, 200))
        for _ in range(n):
            filed_offset = rng.integers(0, span)
            filed        = start + pd.Timedelta(days=int(filed_offset))
            unresolved   = rng.random() < 0.15
            if unresolved:
                resolved = pd.NaT
            else:
                res_days = rng.integers(1, 45)
                resolved = filed + pd.Timedelta(days=int(res_days))
                if resolved > end:
                    resolved = pd.NaT
            rows.append({
                "ward_id":       ward,
                "date_filed":    filed,
                "date_resolved": resolved,
                "type":          rng.choice(complaint_types),
            })
    return pd.DataFrame(rows)


# ===========================================================================
# 5. NDMA FLOOD EVENTS
# ===========================================================================

def fetch_ndma_flood_events(city: str) -> pd.DataFrame:
    """
    Load NDMA historical flood-event records and return per-ward aggregates.

    Source file: data/ndma/{city}_floods.csv
    Expected columns: ward_id, year, flooded (0/1), damage_crore

    Returns
    -------
    pd.DataFrame
        Columns: ward_id, flood_frequency, avg_damage_crore, total_flood_years
    """
    path = NDMA_DIR / f"{city.lower()}_floods.csv"

    if path.exists():
        logger.info(f"[ndma] Loading {path}")
        df = pd.read_csv(path)
    else:
        logger.warning(
            f"[ndma] ⚠ {path} not found — generating SYNTHETIC NDMA flood event data."
        )
        df = _synthetic_ndma(city)

    agg = df.groupby("ward_id").agg(
        flood_frequency   = ("flooded",      "mean"),
        avg_damage_crore  = ("damage_crore", "mean"),
        total_flood_years = ("flooded",      "sum"),
    ).reset_index()

    agg["flood_frequency"]   = agg["flood_frequency"].round(3)
    agg["avg_damage_crore"]  = agg["avg_damage_crore"].round(2)
    agg["total_flood_years"] = agg["total_flood_years"].astype(int)

    logger.info(
        f"[ndma] {city}: {len(agg)} wards | "
        f"avg flood freq={agg['flood_frequency'].mean():.2f}"
    )
    return agg


def _synthetic_ndma(city: str) -> pd.DataFrame:
    """Generate synthetic NDMA records covering 2010–2024 for all wards."""
    rng   = _rng(city)
    wards = [f"W{i:02d}" for i in range(1, N_WARDS + 1)]
    years = list(range(2010, 2025))
    rows  = []
    for ward in wards:
        p_flood = float(rng.beta(a=2, b=5))
        for year in years:
            flooded      = int(rng.random() < p_flood)
            damage_crore = round(float(rng.exponential(scale=8.0)) * flooded, 2)
            rows.append({
                "ward_id":      ward,
                "year":         year,
                "flooded":      flooded,
                "damage_crore": damage_crore,
            })
    return pd.DataFrame(rows)


# ===========================================================================
# 6. FEATURE STORE — merge everything
# ===========================================================================

def build_feature_store(city: str, date_range: Tuple[str, str] = ("2023-06-01", "2023-09-30")) -> pd.DataFrame:
    """
    Merge all feature sources on ward_id and save a parquet feature store.

    Returns
    -------
    pd.DataFrame with one row per ward and all engineered features.
    """
    city_key = city.lower()
    logger.info(f"═══ Building feature store for {city} ({date_range[0]} → {date_range[1]}) ═══")

    df_rain   = fetch_imd_rainfall(city_key, date_range)
    gdf_sinks = fetch_dem_terrain(city_key)
    gdf_wards = fetch_ward_boundaries(city_key)
    df_compl  = fetch_municipal_complaints(city_key, date_range)
    df_ndma   = fetch_ndma_flood_events(city_key)

    logger.info("[feature_store] Spatial join: sink points → ward polygons")
    wards_proj = gdf_wards.to_crs("EPSG:32643")
    sinks_proj = gdf_sinks.to_crs("EPSG:32643")

    joined = gpd.sjoin(sinks_proj, wards_proj[["ward_id", "geometry"]], how="left", predicate="within")

    sink_agg = (
        joined.groupby("ward_id_right")
        .agg(
            low_lying_sink_count = ("elevation_m", "count"),
            min_elevation_m      = ("elevation_m", "min"),
            avg_elevation_m      = ("elevation_m", "mean"),
        )
        .reset_index()
        .rename(columns={"ward_id_right": "ward_id"})
    )
    sink_agg["min_elevation_m"] = sink_agg["min_elevation_m"].round(2)
    sink_agg["avg_elevation_m"] = sink_agg["avg_elevation_m"].round(2)

    base = gdf_wards[["ward_id", "population"]].copy()
    if "population" not in base.columns:
        base["population"] = np.nan

    df = (
        base
        .merge(df_rain,  on="ward_id", how="left")
        .merge(sink_agg, on="ward_id", how="left")
        .merge(df_compl, on="ward_id", how="left")
        .merge(df_ndma,  on="ward_id", how="left")
    )

    df["complaints_per_1k"] = (
        df["complaint_count"] / (df["population"] / 1000)
    ).round(3)

    df["flood_risk_proxy"] = (
          0.35 * df["flood_frequency"].fillna(0)
        + 0.25 * (df["avg_rainfall_mm_per_monsoon"].fillna(0) / df["avg_rainfall_mm_per_monsoon"].max())
        + 0.20 * (1 - df["avg_elevation_m"].fillna(df["avg_elevation_m"].median())
                      / df["avg_elevation_m"].max())
        + 0.10 * df["unresolved_ratio"].fillna(0)
        + 0.10 * (df["low_lying_sink_count"].fillna(0) / df["low_lying_sink_count"].max())
    ).round(4)

    out_path = BASE_DIR / "data" / f"feature_store_{city_key}.parquet"
    df.to_parquet(out_path, index=False)
    logger.info(f"[feature_store] ✓ Saved → {out_path}  shape={df.shape}")

    return df


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    city = sys.argv[1] if len(sys.argv) > 1 else "Mumbai"
    df   = build_feature_store(city)
    print(f"\n{'═'*55}")
    print(f"  Feature store for {city}")
    print(f"  Shape   : {df.shape}")
    print(f"  Columns : {list(df.columns)}")
    print(f"{'═'*55}\n")
    print(df.head(5).to_string(index=False))