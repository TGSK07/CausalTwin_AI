"""Core API controller functions shared by FastAPI and Starlette runtime."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.causal.discovery import discover_causal_graph
from backend.causal.optimizer import optimize_minimum_cost_intervention
from backend.causal.scm import StructuralCausalModel, compute_baseline_state
from backend.ingestion.sanitizer import (
    prepare_causal_fitting_dataframe,
    sanitize_dataframe,
    sanitize_uploaded_file,
)
from backend.ingestion.semantic_profiler import (
    generate_semantic_profile,
    select_top_features_by_mi,
)
from backend.services.profiler import profile_dataset
from backend.services.store import DatasetSession, store
from backend.services.synthetic import generate_synthetic_manufacturing_data


class APIError(Exception):
    """Structured HTTP error with status code."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _enrich_profile_with_semantics(
    sanitized_df: Any,
    profile: Dict[str, Any],
    sanitizer_report: Dict[str, Any],
    semantic_profile: Dict[str, Any],
    is_synthetic_demo: bool = False,
) -> Dict[str, Any]:
    """Attach semantic roles, tooltips, MI-capped auto-selected variables, and smart outcome defaults."""
    sem_cols = semantic_profile.get("columns", {})
    excluded_map = sanitizer_report.get("auto_excluded", {})

    for var in profile.get("variables", []):
        name = var["name"]
        meta = sem_cols.get(name, {})
        var["semantic_role"] = meta.get("role", "controllable_lever")
        var["is_actionable"] = bool(meta.get("is_actionable", True))
        var["reasoning"] = meta.get("reasoning", "")

    if not is_synthetic_demo and semantic_profile.get("primary_outcome"):
        profile["suggested_outcome"] = semantic_profile["primary_outcome"]
        profile["outcome_goal"] = semantic_profile.get("outcome_goal", profile.get("outcome_goal", "minimize"))
        profile["outcome_confidence"] = "high"
        profile["needs_confirmation"] = False
        profile["outcome_reasoning"] = semantic_profile.get("outcome_reasoning", "")
        # Remove the generic inconclusive outcome warning now that semantic profiling resolved Y
        profile["warnings"] = [
            w
            for w in profile.get("warnings", [])
            if "could not be conclusively identified" not in w.lower()
        ]
    else:
        profile["outcome_reasoning"] = (
            semantic_profile.get("outcome_reasoning")
            or f"Selected '{profile.get('suggested_outcome')}' as primary outcome KPI."
        )

    # Cap auto-selected candidate variables to top 12 features ranked by MI with Y
    # (excluding >40% missing, IDs, zero-variance, timestamps, and collinear twins)
    outcome = profile.get("suggested_outcome")
    eligible_for_auto = [
        c
        for c in sanitizer_report.get("recommended_candidates", profile.get("usable_variables", []))
        if c not in excluded_map
        and sem_cols.get(c, {}).get("role") not in {"timestamp", "ignore"}
    ]
    if outcome and outcome not in eligible_for_auto and outcome in sanitized_df.columns:
        eligible_for_auto.append(outcome)

    auto_selected, mi_scores = select_top_features_by_mi(
        sanitized_df, outcome, eligible_for_auto, max_features=12, seed=42
    )

    profile["auto_selected_variables"] = auto_selected
    profile["mi_scores"] = mi_scores
    profile["sanitizer_report"] = sanitizer_report
    profile["semantic_profile"] = semantic_profile
    profile["potential_treatments"] = [
        c
        for c in auto_selected
        if c != outcome and sem_cols.get(c, {}).get("is_actionable", True)
    ]
    return profile


def _build_default_constraints(
    session: DatasetSession,
    scm: StructuralCausalModel,
    outcome: str,
) -> Tuple[Dict[str, Dict[str, Any]], str, str]:
    """Build transparent default intervention constraints using semantic actionability & real sanitized bounds.

    - Synthetic demo: exposes editable operational demonstration costs.
    - Uploaded data: NEVER invents monetary costs; sets unit_cost=None, locks
      exogenous_context & sensor_proxy variables (is_actionable=False), and uses
      real sanitized [min, max] bounds (never sentinels like -200).
    """
    is_demo = bool(session.synthetic_metadata and session.synthetic_metadata.get("is_synthetic_demo"))
    demo_meta = (
        session.synthetic_metadata.get("intervention_metadata", {})
        if session.synthetic_metadata
        else {}
    )
    sem_cols = (session.semantic_profile or {}).get("columns", {})
    constraints: Dict[str, Dict[str, Any]] = {}

    for var in scm.nodes:
        if var == outcome:
            continue
        st = scm.node_stats[var]
        sem_meta = sem_cols.get(var, {})
        sem_role = sem_meta.get("role", "controllable_lever")
        sem_reasoning = sem_meta.get("reasoning", "")

        if is_demo and var in demo_meta:
            m = demo_meta[var]
            actionable = bool(m.get("actionable", True))
            constraints[var] = {
                "actionable": actionable,
                "locked_by_semantic": not actionable,
                "role": sem_role,
                "reasoning": sem_reasoning or str(m.get("cost_rationale", "")),
                "min_bound": float(m.get("min_bound", st["min"])),
                "max_bound": float(m.get("max_bound", st["max"])),
                "unit_cost": float(m["unit_cost"]),
                "fixed_cost": float(m.get("fixed_cost", 0.0)),
                "unit": str(m.get("unit", "")),
                "cost_rationale": str(m.get("cost_rationale", "")),
                "observed_min": round(st["min"], 4),
                "observed_max": round(st["max"], 4),
                "std": round(st["std"], 4),
            }
        else:
            is_actionable = bool(sem_meta.get("is_actionable", sem_role == "controllable_lever"))
            if sem_role in {"exogenous_context", "sensor_proxy", "timestamp", "ignore"}:
                is_actionable = False
            constraints[var] = {
                "actionable": is_actionable,
                "locked_by_semantic": not is_actionable,
                "role": sem_role,
                "reasoning": sem_reasoning
                or "User-configurable. Leave cost blank to minimize standardized effort (σ-shift).",
                "min_bound": round(st["min"], 4),
                "max_bound": round(st["max"], 4),
                "unit_cost": None,
                "fixed_cost": 0.0,
                "unit": "",
                "cost_rationale": sem_reasoning
                or "User-configurable. Leave cost blank to minimize standardized effort (σ-shift).",
                "observed_min": round(st["min"], 4),
                "observed_max": round(st["max"], 4),
                "std": round(st["std"], 4),
            }

    if is_demo:
        return constraints, "demo_operational", "USD"
    return constraints, "normalized_effort", "effort (σ)"


def handle_load_synthetic() -> Dict[str, Any]:
    """Generate and register the synthetic manufacturing demonstration dataset."""
    df, meta = generate_synthetic_manufacturing_data(n_samples=720, seed=42, save_csv=True)
    # Keep all 8 synthetic physical variables intact for the known ground-truth demo
    sanitized_df, sanitizer_report = sanitize_dataframe(
        df, delimiter=",", collinearity_threshold=0.9999
    )
    profile = profile_dataset(
        sanitized_df,
        meta["dataset_name"],
        synthetic_metadata=meta,
        sanitizer_report=sanitizer_report,
    )
    semantic_profile = generate_semantic_profile(sanitized_df, profile, sanitizer_report)
    profile = _enrich_profile_with_semantics(
        sanitized_df,
        profile,
        sanitizer_report,
        semantic_profile,
        is_synthetic_demo=True,
    )
    session = store.create(
        sanitized_df,
        profile,
        synthetic_metadata=meta,
        sanitizer_report=sanitizer_report,
        semantic_profile=semantic_profile,
    )
    return {
        "dataset_id": session.dataset_id,
        "profile": profile,
    }


def handle_upload_dataset(
    filename: str,
    content: bytes,
    llm_callable: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Ingest, sanitize, semantically profile, and register any user CSV/Excel dataset."""
    if not filename:
        raise APIError("Filename is required.", status_code=400)
    if not content:
        raise APIError("Uploaded file is empty.", status_code=400)
    try:
        sanitized_df, sanitizer_report = sanitize_uploaded_file(filename, content)
    except ValueError as exc:
        raise APIError(str(exc), status_code=400) from exc
    except Exception as exc:
        raise APIError(f"Failed to parse uploaded file: {exc}", status_code=400) from exc

    profile = profile_dataset(
        sanitized_df,
        dataset_name=filename,
        synthetic_metadata=None,
        sanitizer_report=sanitizer_report,
    )
    semantic_profile = generate_semantic_profile(
        sanitized_df,
        profile,
        sanitizer_report,
        llm_callable=llm_callable,
    )
    profile = _enrich_profile_with_semantics(
        sanitized_df,
        profile,
        sanitizer_report,
        semantic_profile,
        is_synthetic_demo=False,
    )
    session = store.create(
        sanitized_df,
        profile,
        synthetic_metadata=None,
        sanitizer_report=sanitizer_report,
        semantic_profile=semantic_profile,
    )
    return {
        "dataset_id": session.dataset_id,
        "profile": profile,
    }


def handle_get_dataset(dataset_id: str) -> Dict[str, Any]:
    session = store.get(dataset_id)
    if session is None:
        raise APIError(f"Dataset session '{dataset_id}' not found.", status_code=404)
    return {
        "dataset_id": session.dataset_id,
        "profile": session.profile,
        "has_graph": session.graph is not None,
        "outcome": session.outcome,
        "outcome_goal": session.outcome_goal,
    }


def handle_discover(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run causal discovery with semantic prior knowledge, fit SCM, and compute smart defaults."""
    dataset_id = str(payload.get("dataset_id", "")).strip()
    session = store.get(dataset_id)
    if session is None:
        raise APIError(f"Dataset session '{dataset_id}' not found.", status_code=404)

    outcome = str(payload.get("outcome") or session.profile.get("suggested_outcome") or "").strip()
    if not outcome or outcome not in session.raw_df.columns:
        raise APIError("A valid outcome variable from the dataset must be specified.", status_code=400)

    selected_vars: List[str] = list(
        payload.get("selected_variables")
        or session.profile.get("auto_selected_variables")
        or session.profile.get("usable_variables")
        or []
    )
    if outcome not in selected_vars:
        selected_vars.append(outcome)

    timestamp_col = payload.get("timestamp_col", session.profile.get("suggested_timestamp"))
    outcome_goal = str(payload.get("outcome_goal") or session.profile.get("outcome_goal") or "minimize")
    if outcome_goal not in {"minimize", "maximize"}:
        outcome_goal = "minimize"

    method = str(payload.get("method") or "direct_lingam")
    alpha = float(np.clip(float(payload.get("alpha", 0.05)), 0.001, 0.25))
    outcome_as_sink = bool(payload.get("outcome_as_sink", True))
    model_type = str(payload.get("model_type") or "linear")
    domain_edges = payload.get("domain_edges") or []
    user_forbidden_edges = payload.get("forbidden_edges") or []
    use_semantic_priors = bool(payload.get("use_semantic_priors", True))
    baseline_mode = str(payload.get("baseline_mode") or "auto")
    baseline_row_index = payload.get("baseline_row_index")

    clean_df, prep_info = prepare_causal_fitting_dataframe(
        session.raw_df, selected_vars, timestamp_col=timestamp_col, interp_limit=3
    )
    if outcome not in clean_df.columns:
        raise APIError(
            f"Outcome variable '{outcome}' could not be prepared for causal analysis (constant, high-cardinality text, or excessive missingness).",
            status_code=400,
        )
    if clean_df.shape[1] < 2 or clean_df.shape[0] < 15:
        raise APIError(
            f"Insufficient usable data after cleaning ({clean_df.shape[0]} rows, {clean_df.shape[1]} variables). Need at least 15 rows and 2 variables.",
            status_code=400,
        )

    # Combine semantic prior knowledge (exogenous_context + semantic forbidden_edges)
    # with any user-specified forbidden edges.
    semantic_roles: Dict[str, str] = {}
    merged_forbidden: List[Any] = list(user_forbidden_edges)
    if use_semantic_priors and session.semantic_profile and not (
        session.synthetic_metadata and session.synthetic_metadata.get("is_synthetic_demo")
    ):
        for col_name, col_meta in session.semantic_profile.get("columns", {}).items():
            semantic_roles[col_name] = col_meta.get("role", "controllable_lever")
        for pair in session.semantic_profile.get("forbidden_edges", []):
            merged_forbidden.append({"source": pair[0], "target": pair[1]})

    gt_graph = (
        session.synthetic_metadata.get("ground_truth_graph")
        if session.synthetic_metadata
        else None
    )

    try:
        graph = discover_causal_graph(
            clean_df=clean_df,
            outcome=outcome,
            method=method,
            alpha=alpha,
            n_bootstrap=20,
            outcome_as_sink=outcome_as_sink,
            domain_edges=domain_edges,
            forbidden_edges=merged_forbidden,
            semantic_roles=semantic_roles,
            ground_truth=gt_graph,
            seed=42,
        )
    except ValueError as exc:
        raise APIError(str(exc), status_code=400) from exc

    dag_edges = [(e["source"], e["target"]) for e in graph["edges"]]

    outcome_bounds: Optional[Tuple[float, float]] = None
    if session.synthetic_metadata and outcome == session.synthetic_metadata.get("default_outcome"):
        outcome_bounds = (0.0, 100.0)

    scm = StructuralCausalModel(
        nodes=list(clean_df.columns),
        edges=dag_edges,
        outcome=outcome,
        model_type=model_type,
        n_bootstrap=30,
        outcome_bounds=outcome_bounds,
        seed=42,
    ).fit(clean_df)

    baseline, baseline_info = compute_baseline_state(
        clean_df=clean_df,
        outcome=outcome,
        mode=baseline_mode,
        outcome_goal=outcome_goal,
        row_index=int(baseline_row_index) if baseline_row_index is not None else None,
        synthetic_metadata=session.synthetic_metadata,
    )

    default_constraints, cost_mode, cost_unit_label = _build_default_constraints(
        session, scm, outcome
    )

    # Dynamic normal-slice median (50th percentile) target threshold:
    # Computed strictly outside the top/bottom 15% high-risk slice so Find
    # Minimum-Cost Intervention is immediately realistic and feasible on first load.
    if session.synthetic_metadata and session.synthetic_metadata.get("default_risk_threshold") is not None:
        default_threshold = float(session.synthetic_metadata["default_risk_threshold"])
    else:
        out_series = clean_df[outcome]
        if outcome_goal == "maximize":
            cutoff = float(out_series.quantile(0.15))
            normal_slice = out_series[out_series > cutoff]
        else:
            cutoff = float(out_series.quantile(0.85))
            normal_slice = out_series[out_series < cutoff]
        ref_series = normal_slice if not normal_slice.empty else out_series
        default_threshold = round(float(ref_series.median()), 3)

    # Persist into session
    session.clean_df = clean_df
    session.preprocessing = prep_info
    session.graph = graph
    session.scm = scm
    session.outcome = outcome
    session.outcome_goal = outcome_goal
    session.baseline = baseline
    session.baseline_info = baseline_info
    session.default_constraints = default_constraints

    return {
        "dataset_id": dataset_id,
        "preprocessing": prep_info,
        "graph": graph,
        "scm_summary": scm.get_model_summary(),
        "baseline": {k: round(v, 4) for k, v in baseline.items()},
        "baseline_info": baseline_info,
        "outcome_goal": outcome_goal,
        "default_threshold": default_threshold,
        "default_constraints": default_constraints,
        "cost_mode": cost_mode,
        "cost_unit_label": cost_unit_label,
    }


def _resolve_baseline(
    session: DatasetSession, payload: Dict[str, Any]
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    if session.clean_df is None or session.outcome is None:
        raise APIError("Run causal discovery before simulating or optimizing.", status_code=400)

    custom_baseline = payload.get("custom_baseline")
    if isinstance(custom_baseline, dict) and session.baseline is not None:
        merged = dict(session.baseline)
        for k, v in custom_baseline.items():
            if k in merged and v is not None:
                merged[k] = float(v)
        return merged, {"mode": "custom", "label": "Custom Baseline State", "description": "User-edited baseline values."}

    mode = payload.get("baseline_mode")
    row_idx = payload.get("baseline_row_index")
    if mode is not None:
        return compute_baseline_state(
            clean_df=session.clean_df,
            outcome=session.outcome,
            mode=str(mode),
            outcome_goal=session.outcome_goal,
            row_index=int(row_idx) if row_idx is not None else None,
            synthetic_metadata=session.synthetic_metadata,
        )

    assert session.baseline is not None and session.baseline_info is not None
    return session.baseline, session.baseline_info


def handle_simulate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run Structural Causal Model do(X = x) intervention simulation."""
    dataset_id = str(payload.get("dataset_id", "")).strip()
    session = store.get(dataset_id)
    if session is None:
        raise APIError(f"Dataset session '{dataset_id}' not found.", status_code=404)
    if session.scm is None:
        raise APIError("Run causal discovery before simulating interventions.", status_code=400)

    interventions = payload.get("interventions")
    if not isinstance(interventions, dict) or not interventions:
        raise APIError("Provide at least one variable intervention in 'interventions'.", status_code=400)

    baseline, baseline_info = _resolve_baseline(session, payload)
    try:
        sim = session.scm.simulate_intervention(baseline, interventions)
    except ValueError as exc:
        raise APIError(str(exc), status_code=400) from exc

    return {
        "dataset_id": dataset_id,
        "baseline_info": baseline_info,
        "simulation": sim,
    }


def handle_optimize(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run minimum-cost feasible intervention optimization."""
    dataset_id = str(payload.get("dataset_id", "")).strip()
    session = store.get(dataset_id)
    if session is None:
        raise APIError(f"Dataset session '{dataset_id}' not found.", status_code=404)
    if session.scm is None:
        raise APIError("Run causal discovery before optimizing interventions.", status_code=400)

    if payload.get("target_threshold") is None:
        raise APIError("'target_threshold' is required.", status_code=400)
    target_threshold = float(payload["target_threshold"])
    outcome_goal = str(payload.get("outcome_goal") or session.outcome_goal or "minimize")
    max_variables = int(payload.get("max_variables", 2))

    # Merge user-provided constraints over defaults
    merged_constraints: Dict[str, Dict[str, Any]] = {
        k: dict(v) for k, v in session.default_constraints.items()
    }
    user_constraints = payload.get("constraints") or {}
    has_custom_cost = False

    if isinstance(user_constraints, dict):
        for var, cfg in user_constraints.items():
            if not isinstance(cfg, dict):
                continue
            base_cfg = merged_constraints.get(var, {})
            updated = dict(base_cfg)
            for key in ("actionable", "min_bound", "max_bound", "unit_cost", "fixed_cost", "unit"):
                if key in cfg:
                    updated[key] = cfg[key]
            if cfg.get("unit_cost") is not None and not (
                session.synthetic_metadata and session.synthetic_metadata.get("is_synthetic_demo")
            ):
                has_custom_cost = True
            merged_constraints[var] = updated

    is_demo = bool(session.synthetic_metadata and session.synthetic_metadata.get("is_synthetic_demo"))
    if payload.get("cost_mode"):
        cost_mode = str(payload["cost_mode"])
    elif has_custom_cost:
        cost_mode = "user_defined"
    elif is_demo:
        cost_mode = "demo_operational"
    else:
        cost_mode = "normalized_effort"

    if payload.get("cost_unit_label"):
        cost_unit_label = str(payload["cost_unit_label"])
    elif cost_mode == "demo_operational":
        cost_unit_label = "USD"
    elif cost_mode == "user_defined":
        cost_unit_label = "cost units"
    else:
        cost_unit_label = "effort (σ)"

    baseline, baseline_info = _resolve_baseline(session, payload)
    result = optimize_minimum_cost_intervention(
        scm=session.scm,
        baseline=baseline,
        target_threshold=target_threshold,
        outcome_goal=outcome_goal,
        constraints=merged_constraints,
        max_variables=max_variables,
        cost_mode=cost_mode,
        cost_currency_label=cost_unit_label,
    )

    return {
        "dataset_id": dataset_id,
        "baseline_info": baseline_info,
        "optimization": result,
    }
