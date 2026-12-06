"""Structural Causal Model (SCM) and Pearl do(X = x) Intervention Engine.

Fits explicit structural equations V_j = f_j(Pa(V_j)) + eps_j on the discovered DAG,
supports both linear (Ridge) and nonlinear (Quadratic Polynomial Ridge) mechanisms,
implements graph mutilation for do(X = x) interventions with recursive downstream
propagation, and quantifies uncertainty via a bootstrap ensemble of SCMs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from backend.causal.discovery import get_ancestors, get_descendants, topological_sort


def _make_regressor(model_type: str) -> Any:
    if model_type == "nonlinear":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
    return Ridge(alpha=1e-2)


class StructuralCausalModel:
    """Fittable Structural Causal Model supporting exact do(X = x) interventions."""

    def __init__(
        self,
        nodes: List[str],
        edges: List[Tuple[str, str]],
        outcome: str,
        model_type: str = "linear",
        n_bootstrap: int = 30,
        outcome_bounds: Optional[Tuple[float, float]] = None,
        seed: int = 42,
    ) -> None:
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.outcome = outcome
        self.model_type = model_type if model_type in {"linear", "nonlinear"} else "linear"
        self.n_bootstrap = n_bootstrap
        self.outcome_bounds = outcome_bounds
        self.seed = seed

        topo = topological_sort(self.nodes, self.edges)
        if topo is None:
            raise ValueError("SCM requires an acyclic graph (DAG).")
        self.topo_order: List[str] = topo

        self.parents: Dict[str, List[str]] = {n: [] for n in self.nodes}
        self.children: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for u, v in self.edges:
            if u in self.children and v in self.parents:
                self.parents[v].append(u)
                self.children[u].append(v)

        self.equations: Dict[str, Any] = {}
        self.boot_equations: List[Dict[str, Any]] = []
        self.node_stats: Dict[str, Dict[str, float]] = {}
        self.cv_r2: Dict[str, float] = {}
        self.residual_stds: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "StructuralCausalModel":
        """Fit structural equations and bootstrap ensemble on observed data."""
        n = len(df)
        for col in self.nodes:
            vals = df[col].to_numpy(dtype=float)
            self.node_stats[col] = {
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)) or 1.0,
                "p05": float(np.quantile(vals, 0.05)),
                "p50": float(np.quantile(vals, 0.50)),
                "p95": float(np.quantile(vals, 0.95)),
            }

        # Fit primary structural equations
        for node in self.topo_order:
            ps = self.parents[node]
            if not ps:
                self.equations[node] = None
                self.cv_r2[node] = 0.0
                self.residual_stds[node] = self.node_stats[node]["std"]
                continue

            X = df[ps].to_numpy(dtype=float)
            y = df[node].to_numpy(dtype=float)
            reg = _make_regressor(self.model_type)
            reg.fit(X, y)
            self.equations[node] = reg

            preds = reg.predict(X)
            resid = y - preds
            self.residual_stds[node] = float(np.std(resid, ddof=1)) if n > 2 else 0.0

            # Honest out-of-fold cross-validated R^2
            if n >= 20:
                kf = KFold(n_splits=min(5, n // 4), shuffle=True, random_state=self.seed)
                oof = np.zeros_like(y)
                for tr, va in kf.split(X):
                    m = _make_regressor(self.model_type)
                    m.fit(X[tr], y[tr])
                    oof[va] = m.predict(X[va])
                ss_res = float(np.sum((y - oof) ** 2))
                ss_tot = float(np.sum((y - np.mean(y)) ** 2))
                self.cv_r2[node] = round(max(-1.0, 1.0 - ss_res / max(ss_tot, 1e-12)), 4)
            else:
                self.cv_r2[node] = round(float(reg.score(X, y)), 4)

        # Fit bootstrap SCM ensemble for real interventional uncertainty intervals
        rng = np.random.default_rng(self.seed)
        self.boot_equations = []
        actual_boots = self.n_bootstrap if n >= 25 else 0
        for _ in range(actual_boots):
            idx = rng.integers(0, n, size=n)
            df_b = df.iloc[idx]
            eq_b: Dict[str, Any] = {}
            for node in self.topo_order:
                ps = self.parents[node]
                if not ps:
                    eq_b[node] = None
                    continue
                reg_b = _make_regressor(self.model_type)
                reg_b.fit(df_b[ps].to_numpy(dtype=float), df_b[node].to_numpy(dtype=float))
                eq_b[node] = reg_b
            self.boot_equations.append(eq_b)

        self.is_fitted = True
        return self

    def _propagate(
        self,
        equations: Dict[str, Any],
        baseline: Dict[str, float],
        interventions: Dict[str, float],
        affected_set: Set[str],
    ) -> Dict[str, float]:
        """Abduction-Action-Prediction propagation under graph mutilation do(X = x)."""
        # Step 1 (Abduction): compute factual noise residuals eps_j^(0) at baseline
        factual_residuals: Dict[str, float] = {}
        for node in self.topo_order:
            eq = equations.get(node)
            if eq is None:
                factual_residuals[node] = 0.0
            else:
                x_base = np.array([[baseline[p] for p in self.parents[node]]], dtype=float)
                factual_residuals[node] = float(baseline[node] - eq.predict(x_base)[0])

        # Step 2 (Action) & Step 3 (Prediction): topological forward pass
        state: Dict[str, float] = {}
        for node in self.topo_order:
            if node in interventions:
                # Graph mutilation: structural equation replaced by constant x
                state[node] = float(interventions[node])
            elif node not in affected_set:
                # Non-descendants of intervened nodes are causally unaffected by do(X = x)
                state[node] = float(baseline[node])
            else:
                eq = equations.get(node)
                if eq is None:
                    state[node] = float(baseline[node])
                else:
                    x_do = np.array([[state[p] for p in self.parents[node]]], dtype=float)
                    pred = float(eq.predict(x_do)[0]) + factual_residuals[node]
                    if node == self.outcome and self.outcome_bounds is not None:
                        pred = float(np.clip(pred, self.outcome_bounds[0], self.outcome_bounds[1]))
                    state[node] = pred
        return state

    def predict_outcome_fast(
        self, baseline: Dict[str, float], interventions: Dict[str, float]
    ) -> float:
        """Fast scalar evaluation of Y under do(X = x) for SciPy optimization loops."""
        affected: Set[str] = set()
        for var in interventions:
            if var in self.children:
                affected |= get_descendants(self.nodes, self.edges, var)
        post = self._propagate(self.equations, baseline, interventions, affected)
        return float(post[self.outcome])

    def simulate_intervention(
        self,
        baseline: Dict[str, float],
        interventions: Dict[str, float],
    ) -> Dict[str, Any]:
        """Full do(X = x) simulation with downstream deltas, paths, and bootstrap 95% CI."""
        if not self.is_fitted:
            raise RuntimeError("SCM must be fitted before simulating interventions.")

        clean_interventions = {
            k: float(v) for k, v in interventions.items() if k in self.nodes
        }
        if not clean_interventions:
            raise ValueError("At least one valid variable in the causal graph must be intervened on.")

        affected_descendants: Set[str] = set()
        for var in clean_interventions:
            affected_descendants |= get_descendants(self.nodes, self.edges, var)
        # Intervened variables themselves are marked 'intervened', not just 'downstream'
        downstream_only = affected_descendants - set(clean_interventions.keys())

        post_state = self._propagate(
            self.equations, baseline, clean_interventions, affected_descendants
        )

        # Bootstrap uncertainty across ensemble of SCM refits
        boot_outcomes: List[float] = []
        boot_deltas: List[float] = []
        for eq_b in self.boot_equations:
            st_b = self._propagate(eq_b, baseline, clean_interventions, affected_descendants)
            y_b = float(st_b[self.outcome])
            boot_outcomes.append(y_b)
            boot_deltas.append(y_b - float(baseline[self.outcome]))

        y_base = float(baseline[self.outcome])
        y_post = float(post_state[self.outcome])
        y_delta = y_post - y_base
        y_pct = (100.0 * y_delta / abs(y_base)) if abs(y_base) > 1e-9 else None

        if boot_outcomes:
            ci_low = float(np.quantile(boot_outcomes, 0.025))
            ci_high = float(np.quantile(boot_outcomes, 0.975))
            delta_ci_low = float(np.quantile(boot_deltas, 0.025))
            delta_ci_high = float(np.quantile(boot_deltas, 0.975))
            uncertainty_std = float(np.std(boot_outcomes, ddof=1)) if len(boot_outcomes) > 1 else 0.0
        else:
            # Fallback analytical residual uncertainty if dataset too small for bootstrap
            se = self.residual_stds.get(self.outcome, 0.0) * 0.25
            ci_low, ci_high = y_post - 1.96 * se, y_post + 1.96 * se
            delta_ci_low, delta_ci_high = y_delta - 1.96 * se, y_delta + 1.96 * se
            uncertainty_std = se

        # Build detailed per-variable impact table in topological order
        variable_effects: List[Dict[str, Any]] = []
        extrapolation_warnings: List[str] = []

        for node in self.topo_order:
            b_val = float(baseline[node])
            p_val = float(post_state[node])
            diff = p_val - b_val
            pct = (100.0 * diff / abs(b_val)) if abs(b_val) > 1e-9 else None

            if node in clean_interventions:
                status = "intervened"
                st = self.node_stats[node]
                if p_val < st["min"] or p_val > st["max"]:
                    extrapolation_warnings.append(
                        f"Intervention on '{node}' ({p_val:.3g}) lies outside observed support [{st['min']:.3g}, {st['max']:.3g}]. Structural extrapolation increases uncertainty."
                    )
            elif node == self.outcome:
                status = "outcome"
            elif node in downstream_only:
                status = "downstream_affected"
            else:
                status = "unaffected"

            variable_effects.append(
                {
                    "variable": node,
                    "baseline": round(b_val, 4),
                    "post_intervention": round(p_val, 4),
                    "delta": round(diff, 4),
                    "percent_change": round(pct, 2) if pct is not None else None,
                    "status": status,
                    "equation_cv_r2": self.cv_r2.get(node, 0.0),
                }
            )

        # Check whether any intervened variable actually has a causal path to the outcome
        outcome_ancestors = get_ancestors(self.nodes, self.edges, self.outcome)
        non_causal_interventions = [
            v for v in clean_interventions if v != self.outcome and v not in outcome_ancestors
        ]
        if non_causal_interventions:
            extrapolation_warnings.append(
                f"Variable(s) {', '.join(non_causal_interventions)} have no directed causal path to '{self.outcome}' in the current DAG, so intervening on them produces zero predicted effect on the outcome."
            )

        # Build human-readable structural propagation explanation
        do_expr = ", ".join(f"{k} = {v:.3g}" for k, v in clean_interventions.items())
        affected_mediators = [
            ve["variable"]
            for ve in variable_effects
            if ve["status"] == "downstream_affected" and abs(ve["delta"]) > 1e-6
        ]
        if affected_mediators:
            path_text = (
                f"Applying do({do_expr}) severs incoming causal edges to the intervened variable(s) "
                f"and propagates sequentially through {', '.join(affected_mediators)} to '{self.outcome}', "
                f"shifting '{self.outcome}' from {y_base:.2f} to {y_post:.2f} ({y_delta:+.2f})."
            )
        elif self.outcome in affected_descendants:
            path_text = (
                f"Applying do({do_expr}) directly affects '{self.outcome}', "
                f"shifting it from {y_base:.2f} to {y_post:.2f} ({y_delta:+.2f})."
            )
        else:
            path_text = (
                f"Applying do({do_expr}) does not reach '{self.outcome}' in the discovered DAG; "
                f"'{self.outcome}' remains at {y_base:.2f}."
            )

        return {
            "do_expression": f"P({self.outcome} | do({do_expr}))",
            "interventions": {k: round(v, 4) for k, v in clean_interventions.items()},
            "model_type": self.model_type,
            "outcome": self.outcome,
            "baseline_outcome": round(y_base, 4),
            "predicted_outcome": round(y_post, 4),
            "outcome_delta": round(y_delta, 4),
            "outcome_percent_change": round(y_pct, 2) if y_pct is not None else None,
            "confidence_interval_95": [round(ci_low, 4), round(ci_high, 4)],
            "delta_confidence_interval_95": [round(delta_ci_low, 4), round(delta_ci_high, 4)],
            "uncertainty_std": round(uncertainty_std, 4),
            "outcome_equation_cv_r2": self.cv_r2.get(self.outcome, 0.0),
            "affected_variables": affected_mediators,
            "variable_effects": variable_effects,
            "explanation": path_text,
            "warnings": extrapolation_warnings,
        }

    def get_model_summary(self) -> Dict[str, Any]:
        """Return fit quality diagnostics for all structural equations."""
        return {
            "model_type": self.model_type,
            "topological_order": self.topo_order,
            "equations": [
                {
                    "variable": node,
                    "parents": self.parents[node],
                    "cv_r2": self.cv_r2.get(node, 0.0),
                    "residual_std": round(self.residual_stds.get(node, 0.0), 4),
                }
                for node in self.topo_order
            ],
        }


def compute_baseline_state(
    clean_df: pd.DataFrame,
    outcome: str,
    mode: str = "auto",
    outcome_goal: str = "minimize",
    row_index: Optional[int] = None,
    synthetic_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Compute a transparent baseline operating state for simulation and optimization."""
    n = len(clean_df)
    if mode == "row" and row_index is not None and 0 <= row_index < n:
        row = clean_df.iloc[row_index]
        return (
            {col: float(row[col]) for col in clean_df.columns},
            {
                "mode": "row",
                "row_index": int(row_index),
                "label": f"Observation Row #{row_index}",
                "description": f"Exact observed values from row {row_index}.",
            },
        )

    if mode == "mean":
        means = clean_df.mean()
        return (
            {col: float(means[col]) for col in clean_df.columns},
            {
                "mode": "mean",
                "label": "Dataset Mean State",
                "description": f"Average values across all {n} observations.",
            },
        )

    # Synthetic demo default: use the recent abnormal degradation window
    if (
        mode in {"auto", "abnormal"}
        and synthetic_metadata
        and synthetic_metadata.get("abnormal_regime_start_index") is not None
    ):
        start_idx = int(synthetic_metadata["abnormal_regime_start_index"])
        window = clean_df.iloc[start_idx:]
        if not window.empty:
            means = window.mean()
            return (
                {col: float(means[col]) for col in clean_df.columns},
                {
                    "mode": "abnormal_window",
                    "label": f"Recent Abnormal Episode (last {len(window)} intervals)",
                    "description": (
                        f"Mean operating state during the abnormal degradation regime "
                        f"(rows {start_idx}–{n - 1}), where {outcome} is elevated."
                    ),
                },
            )

    # General uploaded dataset default: select high-risk (or underperforming) slice
    if mode in {"auto", "abnormal"} and outcome in clean_df.columns and n >= 10:
        if outcome_goal == "maximize":
            q = float(clean_df[outcome].quantile(0.15))
            slice_df = clean_df[clean_df[outcome] <= q]
            desc = f"Mean of lowest 15% '{outcome}' observations (<= {q:.3g})."
            label = f"Underperforming Slice (bottom 15% {outcome})"
        else:
            q = float(clean_df[outcome].quantile(0.85))
            slice_df = clean_df[clean_df[outcome] >= q]
            desc = f"Mean of highest 15% '{outcome}' observations (>= {q:.3g})."
            label = f"High-Risk Slice (top 15% {outcome})"

        if not slice_df.empty:
            means = slice_df.mean()
            return (
                {col: float(means[col]) for col in clean_df.columns},
                {"mode": "high_risk_slice", "label": label, "description": desc},
            )

    means = clean_df.mean()
    return (
        {col: float(means[col]) for col in clean_df.columns},
        {
            "mode": "mean",
            "label": "Dataset Mean State",
            "description": f"Average values across all {n} observations.",
        },
    )
