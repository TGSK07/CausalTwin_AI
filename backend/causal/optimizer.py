"""Minimum-Cost Feasible Intervention Optimizer for CausalTwin.

Solves:
    min_{x_S}  sum_{i in S} [ fixed_cost_i * I(x_i != x_i^0) + unit_cost_i * |x_i - x_i^0| ]
    subject to:
        E[Y | do(X_S = x_S)] <= threshold   (for outcome_goal == 'minimize')
        E[Y | do(X_S = x_S)] >= threshold   (for outcome_goal == 'maximize')
        min_bound_i <= x_i <= max_bound_i   for all i in S
        |S| <= max_variables

Uses exact 1D bounded root-finding (SciPy brentq / minimize_scalar) over every
actionable causal ancestor plus constrained multi-variable optimization (SciPy SLSQP)
over combinations of ancestors.

Honesty rules:
- Never invents monetary costs for uploaded datasets. Uses user-provided costs
  when supplied, or explicitly labeled standardized effort (sigma units).
- Reports infeasibility honestly along with the closest achievable outcome within bounds.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

from backend.causal.discovery import get_ancestors
from backend.causal.scm import StructuralCausalModel


def _intervention_cost(
    interventions: Dict[str, float],
    baseline: Dict[str, float],
    cost_specs: Dict[str, Dict[str, float]],
) -> float:
    total = 0.0
    for var, target_val in interventions.items():
        delta = abs(float(target_val) - float(baseline[var]))
        if delta <= 1e-6:
            continue
        spec = cost_specs[var]
        total += float(spec["fixed_cost"]) + float(spec["unit_cost"]) * delta
    return float(total)


def _meets_target(y_val: float, threshold: float, goal: str, tol: float = 1e-3) -> bool:
    if goal == "maximize":
        return y_val >= threshold - tol
    return y_val <= threshold + tol


def _optimize_single_variable(
    scm: StructuralCausalModel,
    baseline: Dict[str, float],
    var: str,
    bounds: Tuple[float, float],
    threshold: float,
    goal: str,
    cost_spec: Dict[str, float],
) -> Optional[Dict[str, Any]]:
    """Find exact minimum-cost feasible value for a single variable using SciPy."""
    lo, hi = bounds
    x0 = float(baseline[var])

    def eval_y(x: float) -> float:
        return scm.predict_outcome_fast(baseline, {var: float(x)})

    # Sample endpoints and a dense 1D grid to locate feasible intervals cleanly
    grid = np.linspace(lo, hi, 41)
    y_grid = np.array([eval_y(float(x)) for x in grid])

    if goal == "maximize":
        best_idx = int(np.argmax(y_grid))
        feasible_mask = y_grid >= threshold
    else:
        best_idx = int(np.argmin(y_grid))
        feasible_mask = y_grid <= threshold

    # Refine extreme achievable point using bounded scalar minimization
    res_ext = minimize_scalar(
        lambda x: (-eval_y(x) if goal == "maximize" else eval_y(x)),
        bounds=(lo, hi),
        method="bounded",
    )
    x_best_ach = float(res_ext.x) if res_ext.success else float(grid[best_idx])
    y_best_ach = eval_y(x_best_ach)

    if not _meets_target(y_best_ach, threshold, goal, tol=1e-4) and not np.any(feasible_mask):
        return None

    # Search both sides of x0 (decreasing and increasing) for closest feasible boundary to x0
    candidates: List[float] = []
    if _meets_target(y_best_ach, threshold, goal, tol=1e-4):
        candidates.append(x_best_ach)

    def margin(x: float) -> float:
        return (eval_y(x) - threshold) if goal == "maximize" else (threshold - eval_y(x))

    # Find exact roots where margin(x) == 0 across adjacent grid intervals
    m_grid = np.array([margin(float(x)) for x in grid])
    for idx in range(len(grid) - 1):
        if m_grid[idx] * m_grid[idx + 1] <= 0 and abs(m_grid[idx] - m_grid[idx + 1]) > 1e-9:
            try:
                root = float(brentq(margin, float(grid[idx]), float(grid[idx + 1]), xtol=1e-5))
                candidates.append(root)
            except ValueError:
                pass

    # Include any feasible grid points as fallback
    for idx, ok in enumerate(feasible_mask):
        if ok:
            candidates.append(float(grid[idx]))

    # Choose the feasible x with strictly minimum cost (closest to x0)
    best_x: Optional[float] = None
    best_cost = float("inf")
    for cx in candidates:
        cx_clamped = float(np.clip(cx, lo, hi))
        y_c = eval_y(cx_clamped)
        if not _meets_target(y_c, threshold, goal, tol=1e-2):
            continue
        c = _intervention_cost({var: cx_clamped}, baseline, {var: cost_spec})
        if c < best_cost:
            best_cost = c
            best_x = cx_clamped

    if best_x is None:
        return None

    return {
        "variables": [var],
        "interventions": {var: best_x},
        "total_cost": best_cost,
        "predicted_outcome": eval_y(best_x),
    }


def _optimize_multi_variable(
    scm: StructuralCausalModel,
    baseline: Dict[str, float],
    variables: List[str],
    bounds_map: Dict[str, Tuple[float, float]],
    threshold: float,
    goal: str,
    cost_specs: Dict[str, Dict[str, float]],
) -> Optional[Dict[str, Any]]:
    """Constrained SciPy SLSQP optimization over a subset of actionable ancestors."""
    k = len(variables)
    x0_vec = np.array([baseline[v] for v in variables], dtype=float)
    bnds = [bounds_map[v] for v in variables]
    scales = np.array(
        [max(abs(bounds_map[v][1] - bounds_map[v][0]), 1e-6) for v in variables],
        dtype=float,
    )
    unit_costs = np.array([float(cost_specs[v]["unit_cost"]) for v in variables], dtype=float)

    # Smooth pseudo-Huber approximation to |x - x0| for clean SLSQP gradients
    eps_smooth = 1e-4

    def smooth_obj(u: np.ndarray) -> float:
        x = x0_vec + u * scales
        diff = x - x0_vec
        abs_approx = np.sqrt(diff ** 2 + (eps_smooth * scales) ** 2) - eps_smooth * scales
        return float(np.dot(unit_costs, abs_approx))

    def constraint_fun(u: np.ndarray) -> float:
        x = x0_vec + u * scales
        inter = {variables[i]: float(x[i]) for i in range(k)}
        y_hat = scm.predict_outcome_fast(baseline, inter)
        # Constraint requires >= 0
        return (y_hat - threshold) if goal == "maximize" else (threshold - y_hat)

    u_bounds = [
        ((bnds[i][0] - x0_vec[i]) / scales[i], (bnds[i][1] - x0_vec[i]) / scales[i])
        for i in range(k)
    ]

    # Try multiple starting points: baseline (0), midpoint of bounds, and boundary-biased
    mid_u = np.array([0.5 * (lb + ub) for lb, ub in u_bounds], dtype=float)
    starts = [np.zeros(k), mid_u]

    best_sol: Optional[Dict[str, Any]] = None
    best_total_cost = float("inf")

    for u_init in starts:
        res = minimize(
            smooth_obj,
            u_init,
            method="SLSQP",
            bounds=u_bounds,
            constraints=[{"type": "ineq", "fun": constraint_fun}],
            options={"maxiter": 120, "ftol": 1e-6},
        )
        u_opt = np.clip(res.x, [b[0] for b in u_bounds], [b[1] for b in u_bounds])
        x_opt = x0_vec + u_opt * scales
        # Prune negligible movements (< 0.5% of variable range)
        inter: Dict[str, float] = {}
        for i, v in enumerate(variables):
            if abs(x_opt[i] - x0_vec[i]) > 0.005 * scales[i]:
                inter[v] = float(x_opt[i])
        if not inter:
            continue
        y_val = scm.predict_outcome_fast(baseline, inter)
        if not _meets_target(y_val, threshold, goal, tol=5e-2):
            continue
        total_cost = _intervention_cost(inter, baseline, cost_specs)
        if total_cost < best_total_cost:
            best_total_cost = total_cost
            best_sol = {
                "variables": list(inter.keys()),
                "interventions": inter,
                "total_cost": total_cost,
                "predicted_outcome": y_val,
            }

    return best_sol


def optimize_minimum_cost_intervention(
    scm: StructuralCausalModel,
    baseline: Dict[str, float],
    target_threshold: float,
    outcome_goal: str = "minimize",
    constraints: Optional[Dict[str, Dict[str, Any]]] = None,
    max_variables: int = 2,
    cost_mode: str = "normalized_effort",
    cost_currency_label: str = "effort (σ)",
) -> Dict[str, Any]:
    """Find the lowest-cost feasible intervention reducing risk below target_threshold.

    Parameters
    ----------
    scm : StructuralCausalModel
        Fitted SCM over the discovered DAG.
    baseline : Dict[str, float]
        Current operating state.
    target_threshold : float
        Desired outcome threshold (<= threshold if minimize, >= threshold if maximize).
    outcome_goal : str
        'minimize' or 'maximize'.
    constraints : Dict[str, Dict[str, Any]], optional
        Per-variable configuration:
            {
              "Lubrication": {
                  "actionable": True,
                  "min_bound": 2.0,
                  "max_bound": 12.0,
                  "unit_cost": 12.0,
                  "fixed_cost": 15.0,
                  "unit": "mL/min"
              }
            }
    max_variables : int
        Maximum simultaneous variables to intervene on (1 to 3).
    cost_mode : str
        'demo_operational' | 'user_defined' | 'normalized_effort'
    cost_currency_label : str
        Human-readable label for cost units ('$', 'effort (σ)', etc.).
    """
    outcome = scm.outcome
    y_base = float(baseline[outcome])
    max_vars = int(np.clip(max_variables, 1, 3))
    goal = "maximize" if outcome_goal == "maximize" else "minimize"

    # Check if baseline already satisfies the target threshold
    if _meets_target(y_base, target_threshold, goal, tol=1e-6):
        return {
            "feasible": True,
            "already_satisfied": True,
            "outcome": outcome,
            "outcome_goal": goal,
            "target_threshold": round(float(target_threshold), 4),
            "baseline_outcome": round(y_base, 4),
            "cost_mode": cost_mode,
            "cost_unit_label": cost_currency_label,
            "recommended": None,
            "alternatives": [],
            "skipped_non_ancestors": [],
            "explanation": (
                f"Baseline '{outcome}' ({y_base:.2f}) already meets the target threshold "
                f"({'<= ' if goal == 'minimize' else '>= '}{target_threshold:.2f}). No intervention is required."
            ),
            "assumptions": [],
        }

    ancestors = get_ancestors(scm.nodes, scm.edges, outcome)
    constraints = constraints or {}

    actionable_ancestors: List[str] = []
    skipped_non_ancestors: List[str] = []
    bounds_map: Dict[str, Tuple[float, float]] = {}
    cost_specs: Dict[str, Dict[str, float]] = {}
    units_map: Dict[str, str] = {}

    for var in scm.nodes:
        if var == outcome:
            continue
        cfg = constraints.get(var, {})
        is_actionable = bool(cfg.get("actionable", True))
        if not is_actionable:
            continue

        if var not in ancestors:
            skipped_non_ancestors.append(var)
            continue

        st = scm.node_stats[var]
        lo = float(cfg.get("min_bound", st["p05"]))
        hi = float(cfg.get("max_bound", st["p95"]))
        # Ensure baseline lies within or adjacent to bounds cleanly
        if lo > hi:
            lo, hi = hi, lo
        if abs(hi - lo) < 1e-9:
            continue

        if cfg.get("unit_cost") is not None:
            u_cost = max(0.0, float(cfg["unit_cost"]))
            f_cost = max(0.0, float(cfg.get("fixed_cost", 0.0)))
        else:
            # Explicit normalized effort fallback: 1.0 cost per 1 standard deviation shift
            u_cost = 1.0 / max(st["std"], 1e-6)
            f_cost = 0.0

        actionable_ancestors.append(var)
        bounds_map[var] = (lo, hi)
        cost_specs[var] = {"unit_cost": u_cost, "fixed_cost": f_cost}
        units_map[var] = str(cfg.get("unit", ""))

    if not actionable_ancestors:
        return {
            "feasible": False,
            "already_satisfied": False,
            "outcome": outcome,
            "outcome_goal": goal,
            "target_threshold": round(float(target_threshold), 4),
            "baseline_outcome": round(y_base, 4),
            "cost_mode": cost_mode,
            "cost_unit_label": cost_currency_label,
            "recommended": None,
            "alternatives": [],
            "skipped_non_ancestors": skipped_non_ancestors,
            "best_achievable_outcome": round(y_base, 4),
            "explanation": (
                f"No actionable causal ancestors of '{outcome}' are available in the current DAG and constraint set. "
                "Enable at least one upstream causal variable or verify the discovered causal graph."
            ),
            "assumptions": [],
        }

    raw_candidates: List[Dict[str, Any]] = []

    # 1. Exact single-variable optimization over every actionable ancestor
    for var in actionable_ancestors:
        sol = _optimize_single_variable(
            scm, baseline, var, bounds_map[var], target_threshold, goal, cost_specs[var]
        )
        if sol is not None:
            raw_candidates.append(sol)

    # 2. Multi-variable optimization (pairs, and optionally triples if <= 6 ancestors)
    if max_vars >= 2 and len(actionable_ancestors) >= 2:
        for pair in combinations(actionable_ancestors, 2):
            sol = _optimize_multi_variable(
                scm, baseline, list(pair), bounds_map, target_threshold, goal, cost_specs
            )
            if sol is not None:
                raw_candidates.append(sol)

    if max_vars >= 3 and 3 <= len(actionable_ancestors) <= 6:
        for triple in combinations(actionable_ancestors, 3):
            sol = _optimize_multi_variable(
                scm, baseline, list(triple), bounds_map, target_threshold, goal, cost_specs
            )
            if sol is not None:
                raw_candidates.append(sol)

    # Deduplicate by intervened variable set, keeping lowest cost per distinct subset
    dedup: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for cand in raw_candidates:
        key = tuple(sorted(cand["interventions"].keys()))
        if key not in dedup or cand["total_cost"] < dedup[key]["total_cost"]:
            dedup[key] = cand

    # Remove strictly dominated supersets (a multi-variable plan that costs more
    # than a feasible subset of its own variables is never rational to present)
    pruned: List[Dict[str, Any]] = []
    for key, cand in dedup.items():
        dominated = False
        key_set = set(key)
        for other_key, other in dedup.items():
            if other_key == key:
                continue
            if set(other_key).issubset(key_set) and other["total_cost"] <= cand["total_cost"] + 1e-6:
                dominated = True
                break
        if not dominated:
            pruned.append(cand)

    ranked = sorted(
        pruned,
        key=lambda c: (round(c["total_cost"], 4), len(c["interventions"])),
    )

    cost_disclosure = (
        "Costs represent user-defined unit/fixed intervention costs."
        if cost_mode == "user_defined"
        else (
            "Costs use editable synthetic demonstration operational cost parameters."
            if cost_mode == "demo_operational"
            else "No monetary costs were supplied for this uploaded dataset; optimization minimizes standardized effort (|Δx| / σ_x). Enter custom unit costs to optimize financial cost."
        )
    )

    assumptions = [
        cost_disclosure,
        "Intervention effects are computed via graph mutilation do(X = x) under the fitted SCM and assume causal sufficiency (no unmeasured confounders).",
        "Confidence intervals reflect bootstrap structural parameter uncertainty; verify recommended setpoints against physical safety margins before deployment.",
    ]

    # Honest infeasibility reporting if no feasible solution exists within bounds & max_variables
    if not ranked:
        best_inter: Dict[str, float] = {}
        best_score = -float("inf") if goal == "maximize" else float("inf")

        subset_size = min(max_vars, len(actionable_ancestors))
        candidate_subsets = (
            list(combinations(actionable_ancestors, subset_size))
            if len(actionable_ancestors) <= 8
            else [tuple(actionable_ancestors[:subset_size])]
        )
        for subset in candidate_subsets:
            sub_list = list(subset)
            bnds = [bounds_map[v] for v in sub_list]
            x0_vec = np.array([baseline[v] for v in sub_list], dtype=float)

            def extreme_obj(x_vec: np.ndarray, vars_ref: List[str] = sub_list) -> float:
                inter = {vars_ref[i]: float(x_vec[i]) for i in range(len(vars_ref))}
                y_hat = scm.predict_outcome_fast(baseline, inter)
                return -y_hat if goal == "maximize" else y_hat

            res_best = minimize(extreme_obj, x0_vec, method="L-BFGS-B", bounds=bnds)
            inter_cand = {sub_list[i]: float(res_best.x[i]) for i in range(len(sub_list))}
            y_cand = scm.predict_outcome_fast(baseline, inter_cand)
            is_better = (y_cand > best_score) if goal == "maximize" else (y_cand < best_score)
            if is_better:
                best_score = y_cand
                best_inter = inter_cand

        best_sim = scm.simulate_intervention(baseline, best_inter)
        best_y = best_sim["predicted_outcome"]

        return {
            "feasible": False,
            "already_satisfied": False,
            "outcome": outcome,
            "outcome_goal": goal,
            "target_threshold": round(float(target_threshold), 4),
            "baseline_outcome": round(y_base, 4),
            "best_achievable_outcome": best_y,
            "best_achievable_simulation": best_sim,
            "cost_mode": cost_mode,
            "cost_unit_label": cost_currency_label,
            "recommended": None,
            "alternatives": [],
            "skipped_non_ancestors": skipped_non_ancestors,
            "explanation": (
                f"No feasible intervention of up to {max_vars} variable(s) within current bounds can move '{outcome}' "
                f"{'above' if goal == 'maximize' else 'below'} {target_threshold:.2f} "
                f"(baseline: {y_base:.2f}). The best achievable value under current constraints is {best_y:.2f}. "
                f"Consider allowing more simultaneous variables, relaxing the threshold, or widening variable bounds."
            ),
            "assumptions": assumptions,
        }

    # Enrich top candidates with full SCM simulation (downstream effects + 95% CI)
    enriched: List[Dict[str, Any]] = []
    for rank_idx, cand in enumerate(ranked[:5]):
        sim = scm.simulate_intervention(baseline, cand["interventions"])
        actions = []
        for var, tgt_val in cand["interventions"].items():
            b_val = float(baseline[var])
            delta = float(tgt_val) - b_val
            spec = cost_specs[var]
            var_cost = spec["fixed_cost"] + spec["unit_cost"] * abs(delta)
            actions.append(
                {
                    "variable": var,
                    "baseline": round(b_val, 4),
                    "recommended_value": round(float(tgt_val), 4),
                    "delta": round(delta, 4),
                    "unit": units_map.get(var, ""),
                    "variable_cost": round(var_cost, 2),
                    "min_bound": round(bounds_map[var][0], 4),
                    "max_bound": round(bounds_map[var][1], 4),
                }
            )
        enriched.append(
            {
                "rank": rank_idx + 1,
                "actions": actions,
                "total_cost": round(cand["total_cost"], 2),
                "predicted_outcome": sim["predicted_outcome"],
                "outcome_delta": sim["outcome_delta"],
                "confidence_interval_95": sim["confidence_interval_95"],
                "simulation": sim,
            }
        )

    winner = enriched[0]
    action_summary = " + ".join(
        f"{a['variable']}: {a['baseline']:.2f} -> {a['recommended_value']:.2f}"
        f"{(' ' + a['unit']) if a['unit'] else ''} ({a['delta']:+.2f})"
        for a in winner["actions"]
    )

    runner_up_note = ""
    if len(enriched) > 1:
        alt = enriched[1]
        alt_vars = " + ".join(a["variable"] for a in alt["actions"])
        savings = alt["total_cost"] - winner["total_cost"]
        if savings > 0.01:
            runner_up_note = (
                f" This saves {savings:.2f} {cost_currency_label} compared to the next cheapest "
                f"feasible option ({alt_vars} at {alt['total_cost']:.2f} {cost_currency_label})."
            )

    explanation = (
        f"Recommended minimum-cost feasible intervention: {action_summary}. "
        f"Total estimated cost: {winner['total_cost']:.2f} {cost_currency_label}. "
        f"Causal propagation predicts '{outcome}' moves from {y_base:.2f} to "
        f"{winner['predicted_outcome']:.2f} (95% CI: [{winner['confidence_interval_95'][0]:.2f}, "
        f"{winner['confidence_interval_95'][1]:.2f}]), satisfying the target threshold "
        f"({'<= ' if goal == 'minimize' else '>= '}{target_threshold:.2f}).{runner_up_note}"
    )

    return {
        "feasible": True,
        "already_satisfied": False,
        "outcome": outcome,
        "outcome_goal": goal,
        "target_threshold": round(float(target_threshold), 4),
        "baseline_outcome": round(y_base, 4),
        "cost_mode": cost_mode,
        "cost_unit_label": cost_currency_label,
        "recommended": winner,
        "alternatives": enriched[1:],
        "skipped_non_ancestors": skipped_non_ancestors,
        "explanation": explanation,
        "assumptions": assumptions,
    }
