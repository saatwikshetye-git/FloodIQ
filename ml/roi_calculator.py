"""
roi_calculator.py
-----------------
Calculates Return on Investment (ROI) for flood mitigation interventions.

For each proposed intervention (e.g., adding pump stations, expanding
drainage, deploying early-warning systems), this module estimates:
  - Expected damage reduction (INR cr) using causal ATE
  - Intervention cost (INR cr)
  - Net benefit and ROI percentage
  - Benefit-Cost Ratio (BCR)

Cost and damage multiplier assumptions are configurable via INTERVENTION_PARAMS.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Intervention parameter library ───────────────────────────────────────────
# cost_per_unit: INR crore per unit increase in treatment variable
# damage_per_severity_unit: INR crore of expected damage per severity unit
# description: human-readable label
INTERVENTION_PARAMS: Dict[str, Dict] = {
    "pump_count": {
        "cost_per_unit": 2.5,           # ~₹2.5 Cr per pump station
        "description": "Install additional pump station",
        "unit": "pump",
    },
    "drainage_coverage": {
        "cost_per_unit": 15.0,          # ~₹15 Cr per 1% coverage increase
        "description": "Expand drainage network by 1%",
        "unit": "% coverage",
    },
    "early_warning_lag": {
        "cost_per_unit": 0.8,           # ~₹0.8 Cr per hour lag reduction
        "description": "Reduce early-warning lag by 1 hour",
        "unit": "hour",
    },
}

# Average economic damage per flood severity unit (city-level estimate, INR Cr)
DEFAULT_DAMAGE_PER_SEVERITY_UNIT: float = 50.0


def compute_roi(
    intervention: str,
    ate: float,
    units_invested: float = 1.0,
    damage_per_severity_unit: float = DEFAULT_DAMAGE_PER_SEVERITY_UNIT,
    params: Optional[Dict] = None,
) -> Dict:
    """
    Compute ROI for a single intervention.

    Args:
        intervention: Key from INTERVENTION_PARAMS (e.g. 'pump_count').
        ate: Average Treatment Effect on flood_severity (from causal_engine).
             Negative ATE = severity reduction.
        units_invested: Number of units of intervention applied.
        damage_per_severity_unit: Economic damage (INR Cr) per severity unit.
        params: Override INTERVENTION_PARAMS defaults if provided.

    Returns:
        dict with keys: intervention, description, units_invested,
                        cost_cr, damage_reduction_cr, net_benefit_cr,
                        roi_pct, bcr
    """
    p = params or INTERVENTION_PARAMS.get(intervention, {})
    cost_per_unit = p.get("cost_per_unit", 1.0)
    description = p.get("description", intervention)
    unit = p.get("unit", "unit")

    total_cost = cost_per_unit * units_invested
    # ATE is effect per 1-unit change; scale by units invested
    severity_reduction = abs(ate) * units_invested if ate < 0 else 0.0
    damage_reduction = severity_reduction * damage_per_severity_unit

    net_benefit = damage_reduction - total_cost
    roi_pct = (net_benefit / total_cost * 100) if total_cost > 0 else 0.0
    bcr = (damage_reduction / total_cost) if total_cost > 0 else 0.0

    result = {
        "intervention": intervention,
        "description": description,
        "unit": unit,
        "units_invested": units_invested,
        "cost_cr": round(total_cost, 2),
        "damage_reduction_cr": round(damage_reduction, 2),
        "net_benefit_cr": round(net_benefit, 2),
        "roi_pct": round(roi_pct, 1),
        "bcr": round(bcr, 2),
    }
    logger.info(
        f"ROI [{intervention}]: cost=₹{total_cost:.1f}Cr, "
        f"damage_saved=₹{damage_reduction:.1f}Cr, ROI={roi_pct:.1f}%"
    )
    return result


def rank_by_roi(
    intervention_ates: List[Dict],
    units_invested: float = 1.0,
    damage_per_severity_unit: float = DEFAULT_DAMAGE_PER_SEVERITY_UNIT,
) -> pd.DataFrame:
    """
    Rank multiple interventions by ROI.

    Args:
        intervention_ates: List of dicts with keys 'intervention' and 'ate',
                           typically from causal_engine.rank_interventions().
        units_invested: Units to simulate for each intervention.
        damage_per_severity_unit: Damage multiplier (INR Cr / severity unit).

    Returns:
        DataFrame sorted by roi_pct descending.
    """
    rows = []
    for item in intervention_ates:
        result = compute_roi(
            intervention=item["intervention"],
            ate=item["ate"],
            units_invested=units_invested,
            damage_per_severity_unit=damage_per_severity_unit,
        )
        rows.append(result)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("roi_pct", ascending=False).reset_index(drop=True)
    return df


def budget_optimizer(
    intervention_ates: List[Dict],
    total_budget_cr: float,
    damage_per_severity_unit: float = DEFAULT_DAMAGE_PER_SEVERITY_UNIT,
) -> pd.DataFrame:
    """
    Greedy budget allocation: maximize total damage reduction within budget.

    Args:
        intervention_ates: List of dicts with 'intervention' and 'ate'.
        total_budget_cr: Available budget in INR Crore.
        damage_per_severity_unit: Damage multiplier.

    Returns:
        DataFrame of selected interventions with allocated units and costs.
    """
    remaining = total_budget_cr
    allocations = []

    # Sort by BCR to greedily pick highest-value interventions first
    ranked = rank_by_roi(intervention_ates, units_invested=1.0, damage_per_severity_unit=damage_per_severity_unit)

    for _, row in ranked.iterrows():
        if remaining <= 0:
            break
        cost_per = INTERVENTION_PARAMS.get(row["intervention"], {}).get("cost_per_unit", 1.0)
        if cost_per <= 0:
            continue
        affordable_units = min(int(remaining // cost_per), 20)  # cap at 20 units
        if affordable_units < 1:
            continue
        result = compute_roi(
            intervention=row["intervention"],
            ate=next(x["ate"] for x in intervention_ates if x["intervention"] == row["intervention"]),
            units_invested=float(affordable_units),
            damage_per_severity_unit=damage_per_severity_unit,
        )
        allocations.append(result)
        remaining -= result["cost_cr"]

    return pd.DataFrame(allocations)
