"""
roi_calculator.py
=================
FloodIQ — Flood Intervention ROI Calculator. Pure math, no ML.

Estimates the return on investment for drain maintenance interventions
using a fixed cost lookup table and causal risk-reduction estimates.

Cost table (INR):
    clear_drain_small    :     12,000
    clear_drain_medium   :     45,000
    clear_drain_major    :    180,000
    desilting_minor      :     25,000
    desilting_major      :    120,000
    CCTV_inspection      :     35,000
    lining_repair_per_m  :      8,000

Public API
----------
estimate_damage_prevented(risk_reduction_pct, ward_exposure_crore) -> float
compute_roi(intervention_dict, ward_exposure_crore)                -> dict
optimize_budget(interventions_with_roi, total_budget_inr)         -> dict
generate_mock_interventions(ward_id, n)                           -> list[dict]

Usage
-----
    python -m ml.roi_calculator
"""

from __future__ import annotations

import sys
import random
from typing import Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Intervention cost lookup table (INR)
# ---------------------------------------------------------------------------
INTERVENTION_COSTS: Dict[str, int] = {
    "clear_drain_small":   12_000,
    "clear_drain_medium":  45_000,
    "clear_drain_major":  180_000,
    "desilting_minor":     25_000,
    "desilting_major":    120_000,
    "CCTV_inspection":     35_000,
    "lining_repair_per_m":  8_000,
}

_CRORE = 1_00_00_000  # 1 crore = 10,000,000 INR


# ===========================================================================
# 1. estimate_damage_prevented
# ===========================================================================

def estimate_damage_prevented(
    risk_reduction_pct: float,
    ward_exposure_crore: float,
) -> float:
    """
    Estimate the economic damage prevented by a given risk reduction.

    Parameters
    ----------
    risk_reduction_pct   : Percentage points of flood risk reduced (0–100).
    ward_exposure_crore  : Total economic exposure of the ward (INR Crore).

    Returns
    -------
    float — damage prevented in INR Crore.
    """
    return (risk_reduction_pct / 100.0) * ward_exposure_crore


# ===========================================================================
# 2. compute_roi
# ===========================================================================

def compute_roi(
    intervention_dict: Dict,
    ward_exposure_crore: float,
) -> Dict:
    """
    Compute cost, damage prevented, and ROI for a single drain intervention.

    Parameters
    ----------
    intervention_dict : dict with keys:
        - drain_id            : str
        - type                : str (must be a key in INTERVENTION_COSTS)
        - risk_reduction_pct  : float (0–100)
        Additional optional keys are preserved in the output.
    ward_exposure_crore : float — total economic exposure of the ward (INR Crore).

    Returns
    -------
    dict with original keys plus:
        cost_inr                 : int    — intervention cost in INR
        damage_prevented_crore   : float  — damage prevented in INR Crore
        damage_prevented_inr     : float  — damage prevented in INR
        roi_ratio                : float  — damage_prevented_inr / cost_inr
        roi_label                : str    — e.g. "1 : ₹191 ROI"
    """
    intervention_type = intervention_dict.get("type", "")
    if intervention_type not in INTERVENTION_COSTS:
        raise ValueError(
            f"Unknown intervention type '{intervention_type}'. "
            f"Valid types: {list(INTERVENTION_COSTS.keys())}"
        )

    risk_reduction_pct = float(intervention_dict.get("risk_reduction_pct", 0.0))

    cost_inr              = INTERVENTION_COSTS[intervention_type]
    damage_prevented_cr   = estimate_damage_prevented(risk_reduction_pct, ward_exposure_crore)
    damage_prevented_inr  = damage_prevented_cr * _CRORE
    roi_ratio             = damage_prevented_inr / cost_inr if cost_inr > 0 else 0.0
    roi_label             = f"1 : ₹{roi_ratio:.0f} ROI"

    return {
        **intervention_dict,
        "cost_inr":               cost_inr,
        "damage_prevented_crore": round(damage_prevented_cr, 4),
        "damage_prevented_inr":   round(damage_prevented_inr, 2),
        "roi_ratio":              round(roi_ratio, 2),
        "roi_label":              roi_label,
    }


# ===========================================================================
# 3. optimize_budget
# ===========================================================================

def optimize_budget(
    interventions_with_roi: List[Dict],
    total_budget_inr: float,
) -> Dict:
    """
    Greedy knapsack: select interventions ranked by ROI until budget is exhausted.

    Parameters
    ----------
    interventions_with_roi : List of dicts from compute_roi() — must contain
                             'cost_inr', 'roi_ratio', 'damage_prevented_crore'.
    total_budget_inr       : Available budget in INR.

    Returns
    -------
    dict with keys:
        selected_interventions       : list[dict] — chosen interventions
        total_cost_inr               : float
        total_damage_prevented_crore : float
        budget_utilization_pct       : float
    """
    # Sort by roi_ratio descending (highest-return interventions first)
    ranked = sorted(interventions_with_roi, key=lambda x: x.get("roi_ratio", 0), reverse=True)

    selected       = []
    spent          = 0.0
    total_dmg_cr   = 0.0

    for item in ranked:
        cost = item.get("cost_inr", 0)
        if spent + cost <= total_budget_inr:
            selected.append(item)
            spent        += cost
            total_dmg_cr += item.get("damage_prevented_crore", 0.0)

    utilization_pct = round((spent / total_budget_inr * 100) if total_budget_inr > 0 else 0.0, 2)

    return {
        "selected_interventions":       selected,
        "total_cost_inr":               round(spent, 2),
        "total_damage_prevented_crore": round(total_dmg_cr, 4),
        "budget_utilization_pct":       utilization_pct,
    }


# ===========================================================================
# 4. generate_mock_interventions
# ===========================================================================

def generate_mock_interventions(ward_id: str, n: int = 8, seed: int = 42) -> List[Dict]:
    """
    Generate synthetic drain intervention records for a ward.

    Used when real drain inspection data is unavailable.

    Parameters
    ----------
    ward_id : Ward identifier string.
    n       : Number of interventions to generate.
    seed    : RNG seed for reproducibility.

    Returns
    -------
    List of n dicts, each with keys: drain_id, ward_id, type, risk_reduction_pct.
    """
    rng = random.Random(seed + sum(ord(c) for c in ward_id))
    types = list(INTERVENTION_COSTS.keys())
    interventions = []

    for i in range(1, n + 1):
        drain_num         = rng.randint(1, 99)
        drain_suffix      = rng.choice(list("ABCDEFGH"))
        risk_reduction    = round(rng.uniform(5.0, 40.0), 1)
        chosen_type       = rng.choice(types)

        interventions.append({
            "drain_id":           f"drain_{drain_num:02d}{drain_suffix}",
            "ward_id":            ward_id,
            "type":               chosen_type,
            "risk_reduction_pct": risk_reduction,
        })

    return interventions


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    ward_id             = "ward_KE"
    total_budget_inr    = 50_00_000     # 50 lakh INR
    ward_exposure_crore = 25.0          # assumed ward economic exposure

    print(f"\n{'═'*70}")
    print(f"  FloodIQ — ROI Calculator  |  Ward: {ward_id}")
    print(f"  Budget: ₹{total_budget_inr:,.0f}    Ward Exposure: ₹{ward_exposure_crore} Cr")
    print(f"{'═'*70}\n")

    # ── Generate mock interventions ───────────────────────────────────────
    interventions = generate_mock_interventions(ward_id, n=8)

    # ── Compute ROI for each ──────────────────────────────────────────────
    with_roi = [compute_roi(iv, ward_exposure_crore) for iv in interventions]

    # ── Action plan table ─────────────────────────────────────────────────
    table_rows = [
        {
            "Drain ID":          r["drain_id"],
            "Type":              r["type"],
            "Risk ↓ %":          f"{r['risk_reduction_pct']:.1f}%",
            "Cost (₹)":          f"₹{r['cost_inr']:,}",
            "Dmg Prevented (Cr)":f"₹{r['damage_prevented_crore']:.3f} Cr",
            "ROI Ratio":         r["roi_label"],
        }
        for r in sorted(with_roi, key=lambda x: x["roi_ratio"], reverse=True)
    ]

    print("  All Interventions (sorted by ROI):")
    print(pd.DataFrame(table_rows).to_string(index=False))

    # ── Optimised budget allocation ───────────────────────────────────────
    plan = optimize_budget(with_roi, total_budget_inr)

    print(f"\n{'─'*70}")
    print(f"  Optimised Action Plan  (Budget: ₹{total_budget_inr:,.0f})")
    print(f"{'─'*70}")

    selected_rows = [
        {
            "Drain ID": r["drain_id"],
            "Type":     r["type"],
            "Cost (₹)": f"₹{r['cost_inr']:,}",
            "ROI":      r["roi_label"],
        }
        for r in plan["selected_interventions"]
    ]
    if selected_rows:
        print(pd.DataFrame(selected_rows).to_string(index=False))
    else:
        print("  (No interventions fit within budget)")

    print(f"\n  Total cost              : ₹{plan['total_cost_inr']:,.0f}")
    print(f"  Total damage prevented  : ₹{plan['total_damage_prevented_crore']:.3f} Cr")
    print(f"  Budget utilisation      : {plan['budget_utilization_pct']:.1f}%")
    print(f"{'═'*70}\n")
