"""Synthetic manufacturing system generator with known ground-truth SCM.

Generates observational time-series/tabular data from explicit structural
equations with non-Gaussian noise so causal discovery algorithms (DirectLiNGAM
and PC) can recover the causal structure without leaking the ground truth.

The known ground-truth DAG and operational cost priors are stored separately
for transparent comparison against discovered edges.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SYNTHETIC_CSV_PATH = DATA_DIR / "synthetic_manufacturing.csv"

SYNTHETIC_VARIABLES: List[str] = [
    "Machine Load",
    "Lubrication",
    "RPM",
    "Pressure",
    "Friction",
    "Temperature",
    "Vibration",
    "Failure Risk",
]

# Known ground-truth causal edges (NEVER passed to discovery algorithms)
GROUND_TRUTH_EDGES: List[Dict[str, Any]] = [
    {
        "source": "Machine Load",
        "target": "RPM",
        "true_coefficient": 18.0,
        "mechanism": "Higher rated load drives higher spindle speed.",
    },
    {
        "source": "Machine Load",
        "target": "Pressure",
        "true_coefficient": 0.42,
        "mechanism": "Higher load raises hydraulic working pressure.",
    },
    {
        "source": "Lubrication",
        "target": "Friction",
        "true_coefficient": -0.068,
        "mechanism": "Lubricant flow directly lowers contact friction.",
    },
    {
        "source": "RPM",
        "target": "Friction",
        "true_coefficient": 0.00018,
        "mechanism": "Faster rotation increases shear friction.",
    },
    {
        "source": "Friction",
        "target": "Temperature",
        "true_coefficient": 82.0,
        "mechanism": "Contact friction dissipates energy as heat.",
    },
    {
        "source": "Pressure",
        "target": "Temperature",
        "true_coefficient": 0.45,
        "mechanism": "Compression pressure adds thermal load.",
    },
    {
        "source": "Friction",
        "target": "Vibration",
        "true_coefficient": 10.2,
        "mechanism": "Surface drag induces mechanical chatter.",
    },
    {
        "source": "RPM",
        "target": "Vibration",
        "true_coefficient": 0.0028,
        "mechanism": "Rotational imbalance scales vibration amplitude.",
    },
    {
        "source": "Temperature",
        "target": "Failure Risk",
        "true_coefficient": 0.65,
        "mechanism": "Thermal stress accelerates bearing degradation.",
    },
    {
        "source": "Vibration",
        "target": "Failure Risk",
        "true_coefficient": 3.6,
        "mechanism": "Excessive vibration drives mechanical fatigue.",
    },
    {
        "source": "Pressure",
        "target": "Failure Risk",
        "true_coefficient": 0.28,
        "mechanism": "High hydraulic pressure strains seals and valves.",
    },
]

# Transparent, editable demonstration operational cost parameters
# Clearly distinguished from uploaded datasets where costs are never invented.
DEMO_INTERVENTION_METADATA: Dict[str, Dict[str, Any]] = {
    "Lubrication": {
        "unit": "mL/min",
        "unit_cost": 12.0,
        "fixed_cost": 15.0,
        "min_bound": 2.0,
        "max_bound": 12.0,
        "actionable": True,
        "cost_rationale": "Low operational cost: increase lubricant pump flow rate.",
    },
    "Machine Load": {
        "unit": "%",
        "unit_cost": 22.0,
        "fixed_cost": 80.0,
        "min_bound": 35.0,
        "max_bound": 95.0,
        "actionable": True,
        "cost_rationale": "High cost: throttling load directly reduces production throughput.",
    },
    "RPM": {
        "unit": "rev/min",
        "unit_cost": 0.55,
        "fixed_cost": 60.0,
        "min_bound": 1400.0,
        "max_bound": 3200.0,
        "actionable": True,
        "cost_rationale": "Medium-high cost: overriding spindle RPM requires drive re-tuning and slows cycle time.",
    },
    "Pressure": {
        "unit": "bar",
        "unit_cost": 18.0,
        "fixed_cost": 50.0,
        "min_bound": 25.0,
        "max_bound": 75.0,
        "actionable": True,
        "cost_rationale": "Medium cost: adjusting relief valves requires line recalibration.",
    },
    "Friction": {
        "unit": "index",
        "unit_cost": 650.0,
        "fixed_cost": 400.0,
        "min_bound": 0.15,
        "max_bound": 0.95,
        "actionable": False,
        "cost_rationale": "Not directly settable in operation without replacing bearings/surfaces.",
    },
    "Temperature": {
        "unit": "°C",
        "unit_cost": 28.0,
        "fixed_cost": 180.0,
        "min_bound": 45.0,
        "max_bound": 135.0,
        "actionable": True,
        "cost_rationale": "Expensive symptom-level mitigation: deploying auxiliary external cooling.",
    },
    "Vibration": {
        "unit": "mm/s",
        "unit_cost": 95.0,
        "fixed_cost": 250.0,
        "min_bound": 1.5,
        "max_bound": 14.0,
        "actionable": False,
        "cost_rationale": "Observed mechanical symptom; requires structural damping hardware.",
    },
    "Failure Risk": {
        "unit": "%",
        "unit_cost": 0.0,
        "fixed_cost": 0.0,
        "min_bound": 0.0,
        "max_bound": 100.0,
        "actionable": False,
        "cost_rationale": "Target outcome variable (cannot be intervened on directly).",
    },
}


def generate_synthetic_manufacturing_data(
    n_samples: int = 720,
    seed: int = 42,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate a synthetic manufacturing dataset from explicit structural equations.

    The first 85% of observations span normal and varied operating conditions;
    the final 15% exhibit an abnormal operating regime (lubrication starvation
    combined with elevated load) so CausalTwin can inspect a realistic failure
    episode while having rich observational variation for causal discovery.
    """
    rng = np.random.default_rng(seed)

    n_normal = int(n_samples * 0.94)
    n_abnormal = n_samples - n_normal

    # Independent exogenous root variables with realistic non-Gaussian operating
    # distributions (production load schedules + lubricant flow regimes).
    # Keeping Machine Load and Lubrication causally independent prevents
    # unmeasured regime-confounding between the two root inputs.
    machine_load = np.clip(
        rng.uniform(40.0, 90.0, n_samples) + rng.laplace(0.0, 2.2, n_samples),
        35.0,
        95.0,
    )

    lub_normal = rng.uniform(4.2, 11.8, n_normal) + rng.laplace(0.0, 0.35, n_normal)
    lub_abnormal = rng.uniform(2.0, 3.4, n_abnormal) + rng.laplace(0.0, 0.18, n_abnormal)
    lubrication = np.clip(np.concatenate([lub_normal, lub_abnormal]), 2.0, 12.0)

    # Structural Equation 1: RPM = f(Machine Load) + eps_rpm
    eps_rpm = rng.laplace(0.0, 48.0, n_samples)
    rpm = 1080.0 + 18.0 * machine_load + eps_rpm

    # Structural Equation 2: Pressure = f(Machine Load) + eps_pressure
    eps_pressure = rng.laplace(0.0, 2.6, n_samples)
    pressure = 20.0 + 0.42 * machine_load + eps_pressure

    # Structural Equation 3: Friction = f(Lubrication, RPM) + eps_friction
    eps_friction = rng.laplace(0.0, 0.032, n_samples)
    friction = 0.58 - 0.068 * lubrication + 0.00018 * rpm + eps_friction
    friction = np.clip(friction, 0.08, 1.15)

    # Structural Equation 4: Temperature = f(Friction, Pressure) + eps_temp
    eps_temp = rng.laplace(0.0, 2.4, n_samples)
    temperature = 24.0 + 82.0 * friction + 0.45 * pressure + eps_temp

    # Structural Equation 5: Vibration = f(Friction, RPM) + eps_vib
    eps_vib = rng.laplace(0.0, 0.42, n_samples)
    vibration = -2.4 + 10.2 * friction + 0.0028 * rpm + eps_vib
    vibration = np.clip(vibration, 0.5, 18.0)

    # Structural Equation 6: Failure Risk = f(Temperature, Vibration, Pressure) + eps_risk
    eps_risk = rng.laplace(0.0, 2.5, n_samples)
    failure_risk = np.clip(
        -60.0 + 0.65 * temperature + 3.6 * vibration + 0.28 * pressure + eps_risk,
        0.0,
        100.0,
    )

    start_time = datetime(2026, 12, 1, 8, 0, 0)
    timestamps = [
        (start_time + timedelta(minutes=10 * i)).isoformat()
        for i in range(n_samples)
    ]

    df = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Machine Load": np.round(machine_load, 2),
            "Lubrication": np.round(lubrication, 2),
            "RPM": np.round(rpm, 1),
            "Pressure": np.round(pressure, 2),
            "Friction": np.round(friction, 4),
            "Temperature": np.round(temperature, 2),
            "Vibration": np.round(vibration, 2),
            "Failure Risk": np.round(failure_risk, 2),
        }
    )

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(SYNTHETIC_CSV_PATH, index=False)

    abnormal_window = df.iloc[n_normal:]
    normal_window = df.iloc[:n_normal]

    metadata: Dict[str, Any] = {
        "is_synthetic_demo": True,
        "dataset_name": "Synthetic CNC Bearing & Hydraulic Line (SNH-AI-01 Demo)",
        "description": (
            "720 ten-minute telemetry records from a simulated rotary manufacturing line. "
            "The final 44 intervals exhibit an abnormal degradation episode driven by "
            "lubrication starvation and elevated load."
        ),
        "default_outcome": "Failure Risk",
        "default_timestamp": "Timestamp",
        "outcome_goal": "minimize",
        "default_risk_threshold": 25.0,
        "abnormal_regime_start_index": n_normal,
        "baseline_summary": {
            "normal_mean_risk": round(float(normal_window["Failure Risk"].mean()), 2),
            "abnormal_mean_risk": round(float(abnormal_window["Failure Risk"].mean()), 2),
            "abnormal_baseline_state": {
                col: round(float(abnormal_window[col].mean()), 4)
                for col in SYNTHETIC_VARIABLES
            },
            "normal_reference_state": {
                col: round(float(normal_window[col].mean()), 4)
                for col in SYNTHETIC_VARIABLES
            },
        },
        "ground_truth_graph": {
            "nodes": SYNTHETIC_VARIABLES,
            "edges": GROUND_TRUTH_EDGES,
            "root_causes": ["Lubrication", "Machine Load"],
            "note": (
                "Known synthetic ground-truth DAG used solely for post-hoc verification. "
                "Causal discovery algorithms never read this ground truth."
            ),
        },
        "intervention_metadata": DEMO_INTERVENTION_METADATA,
    }

    return df, metadata
