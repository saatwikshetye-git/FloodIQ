"""
causal_engine.py
----------------
Causal inference engine for FloodIQ using DoWhy + pgmpy.

Identifies causal drivers of flood severity and estimates the
Average Treatment Effect (ATE) of interventions such as:
  - Installing additional pump stations
  - Increasing drainage coverage
  - Reducing early-warning lag

The causal graph encodes domain knowledge about flood causality.
"""

import logging
from typing import Dict, Optional

import pandas as pd
import dowhy
from dowhy import CausalModel

logger = logging.getLogger(__name__)

# ── Causal graph (GML format) ────────────────────────────────────────────────
# Nodes and directed edges encoding flood domain knowledge.
CAUSAL_GRAPH = """
graph [
  directed 1
  node [ id "rainfall"            label "rainfall" ]
  node [ id "low_lying_area_pct"  label "low_lying_area_pct" ]
  node [ id "drainage_coverage"   label "drainage_coverage" ]
  node [ id "pump_count"          label "pump_count" ]
  node [ id "early_warning_lag"   label "early_warning_lag" ]
  node [ id "population_density"  label "population_density" ]
  node [ id "flood_severity"      label "flood_severity" ]

  edge [ source "rainfall"           target "flood_severity" ]
  edge [ source "low_lying_area_pct" target "flood_severity" ]
  edge [ source "drainage_coverage"  target "flood_severity" ]
  edge [ source "pump_count"         target "flood_severity" ]
  edge [ source "early_warning_lag"  target "flood_severity" ]
  edge [ source "population_density" target "flood_severity" ]
  edge [ source "rainfall"           target "drainage_coverage" ]
]
"""


def build_model(
    df: pd.DataFrame,
    treatment: str,
    outcome: str = "flood_severity",
    graph: Optional[str] = None,
) -> CausalModel:
    """
    Instantiate a DoWhy CausalModel.

    Args:
        df: Observational data.
        treatment: Column name of the treatment variable (e.g. 'pump_count').
        outcome: Column name of the outcome variable.
        graph: Optional GML causal graph string; defaults to CAUSAL_GRAPH.

    Returns:
        Configured DoWhy CausalModel.
    """
    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=outcome,
        graph=graph or CAUSAL_GRAPH,
    )
    logger.info(f"Causal model built: treatment={treatment}, outcome={outcome}")
    return model


def estimate_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str = "flood_severity",
    method: str = "backdoor.linear_regression",
) -> Dict:
    """
    Estimate the Average Treatment Effect (ATE) of an intervention.

    Args:
        df: Observational DataFrame.
        treatment: Treatment variable column name.
        outcome: Outcome variable column name.
        method: DoWhy estimation method name.

    Returns:
        dict with keys: treatment, outcome, ate, estimand, refutation_summary
    """
    model = build_model(df, treatment=treatment, outcome=outcome)

    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    logger.info(f"Identified estimand:\n{identified_estimand}")

    estimate = model.estimate_effect(
        identified_estimand,
        method_name=method,
        confidence_intervals=True,
    )
    ate_value = estimate.value
    logger.info(f"ATE of '{treatment}' on '{outcome}': {ate_value:.4f}")

    # Robustness check via random common cause refutation
    refutation = model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="random_common_cause",
    )
    logger.info(f"Refutation result:\n{refutation}")

    return {
        "treatment": treatment,
        "outcome": outcome,
        "ate": ate_value,
        "estimand": str(identified_estimand),
        "refutation_summary": str(refutation),
    }


def rank_interventions(df: pd.DataFrame, outcome: str = "flood_severity") -> pd.DataFrame:
    """
    Rank all available interventions by their absolute ATE on flood severity.

    Args:
        df: Observational DataFrame.
        outcome: Outcome variable.

    Returns:
        DataFrame sorted by |ATE| descending with columns:
        [intervention, ate, direction]
    """
    treatments = ["drainage_coverage", "pump_count", "early_warning_lag"]
    results = []
    for t in treatments:
        if t in df.columns:
            try:
                res = estimate_ate(df, treatment=t, outcome=outcome)
                results.append({
                    "intervention": t,
                    "ate": res["ate"],
                    "direction": "reduces severity" if res["ate"] < 0 else "increases severity",
                })
            except Exception as e:
                logger.warning(f"ATE estimation failed for {t}: {e}")

    ranking = pd.DataFrame(results)
    if not ranking.empty:
        ranking["abs_ate"] = ranking["ate"].abs()
        ranking = ranking.sort_values("abs_ate", ascending=False).drop(columns="abs_ate")
    return ranking
