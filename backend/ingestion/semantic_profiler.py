"""LLM Semantic Profiler & Domain Prior Generator for CausalTwin.

Sends ONLY sanitized column names, inferred types, min/median/max stats, and
3 sample rows to a configured LLM (Gemini / OpenAI / OpenAI-compatible endpoint)
for structured JSON classification of every column into causal roles, actionability,
optimization goal, forbidden physical/domain edges, and 1-sentence UI tooltips.

When no LLM API key is configured (or when running offline/in sandbox), falls back
seamlessly to a domain-agnostic deterministic semantic guardrail classifier so
uploads remain zero-config and reliable across Air Quality, Manufacturing, SaaS,
Finance, Marketing, and Healthcare datasets.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression


VALID_ROLES = {
    "outcome_kpi",
    "controllable_lever",
    "exogenous_context",
    "sensor_proxy",
    "timestamp",
    "ignore",
}

OUTCOME_PATTERNS: List[Tuple[re.Pattern[str], int, str, str]] = [
    (re.compile(r"^failure[\s_]*risk$", re.I), 100, "minimize", "Primary system failure risk KPI targeted for risk reduction."),
    (re.compile(r"^co\s*\(gt\)$", re.I), 98, "minimize", "Ground-truth Carbon Monoxide (CO) air pollutant concentration targeted for reduction."),
    (re.compile(r"^(pm2\.?5|pm10|aqi|air[\s_]*quality[\s_]*index)$", re.I), 96, "minimize", "Primary ambient air quality / pollution index targeted for reduction."),
    (re.compile(r"(defect|fault|scrap|failure|downtime|incident|outage)", re.I), 92, "minimize", "Operational defect/failure KPI targeted for minimization."),
    (re.compile(r"(latency|p99|p95|response[\s_]*time|delay|error[\s_]*rate|timeout)", re.I), 90, "minimize", "Service performance / latency KPI targeted for minimization."),
    (re.compile(r"(churn|attrition|default|fraud|delinquen|readmission|mortality)", re.I), 90, "minimize", "Adverse business/clinical risk KPI targeted for minimization."),
    (re.compile(r"(conversion|yield|revenue|profit|retention|uptime|throughput|efficiency|accuracy|satisfaction|nps)", re.I), 85, "maximize", "Positive performance KPI targeted for maximization."),
    (re.compile(r"(risk|loss|cost|outcome|target|label)$", re.I), 78, "minimize", "Designated target outcome metric."),
]

EXOGENOUS_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(t|temp[\s_]*ambient|ambient[\s_]*temp|outdoor[\s_]*temp|air[\s_]*temp)$", re.I), "Ambient weather temperature is an external environmental context that cannot be directly controlled."),
    (re.compile(r"^(rh|relative[\s_]*humidity|humidity)$", re.I), "Relative humidity is an uncontrollable meteorological condition."),
    (re.compile(r"^(ah|absolute[\s_]*humidity)$", re.I), "Absolute humidity is an external atmospheric context variable."),
    (re.compile(r"(ambient|weather|wind|rain|precip|barometric|season|holiday|day[\s_]*of[\s_]*week|month|year)", re.I), "External environmental or calendar context outside operational control."),
    (re.compile(r"^(age|gender|sex|region|country|state|city|zipcode|postal|location|demograph)", re.I), "Exogenous demographic or geographic context variable (not directly actionable)."),
]

SENSOR_PROXY_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"^pt08\.s\d", re.I), "Passive metal-oxide sensor resistance proxy responding to pollutant concentrations rather than causing them."),
    (re.compile(r"(sensor[\s_]*reading|sensor[\s_]*val|raw[\s_]*adc|probe|gauge|telemetry[\s_]*raw)", re.I), "Passive sensor proxy measurement; intervening on the reading does not alter the underlying physical state."),
    (re.compile(r"^(friction|vibration|queue[\s_]*depth)$", re.I), "Intermediate observed system symptom/proxy driven by upstream levers rather than directly set."),
]

LEVER_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"(lubricat|load|rpm|pressure|speed|flow|throttle|voltage|current|cooling|setpoint|valve|feed[\s_]*rate)", re.I), "Controllable operational process lever suitable for direct intervention."),
    (re.compile(r"(cache|worker|thread|replica|instance|memory|pool|batch|timeout|rate[\s_]*limit|concurrency)", re.I), "Controllable system capacity/configuration lever."),
    (re.compile(r"(spend|budget|discount|price|promo|bid|coupon|staff|capacity|dosage|dose|treatment)", re.I), "Controllable business/operational policy lever."),
    (re.compile(r"^(nox|no2|c6h6|so2|o3)\s*\(gt\)$", re.I), "Controllable combustion/traffic co-pollutant emission precursor (true concentration)."),
]


def build_llm_schema_payload(
    sanitized_df: pd.DataFrame,
    profile: Dict[str, Any],
    sanitizer_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Build compact schema-only metadata (stats + 3 sample rows) for LLM semantic profiling."""
    col_summaries: List[Dict[str, Any]] = []
    excluded_map = sanitizer_report.get("auto_excluded", {})

    for var in profile.get("variables", []):
        name = var["name"]
        stats = var.get("stats") or {}
        entry: Dict[str, Any] = {
            "name": name,
            "inferred_type": var.get("inferred_type"),
            "missing_pct": var.get("missing_pct", 0.0),
            "n_unique": var.get("n_unique", 0),
        }
        if "min" in stats:
            entry["min"] = stats.get("min")
            entry["median"] = stats.get("p50", stats.get("mean"))
            entry["max"] = stats.get("max")
        if name in excluded_map:
            entry["sanitizer_excluded_reason"] = excluded_map[name].get("reason")
        col_summaries.append(entry)

    # 3 representative non-null-preferred sample rows
    complete_rows = sanitized_df.dropna(how="all").head(3).replace({np.nan: None})
    sample_rows = complete_rows.to_dict(orient="records")

    return {
        "dataset_name": profile.get("dataset_name", "uploaded_dataset"),
        "n_rows": profile.get("n_rows", len(sanitized_df)),
        "columns": col_summaries,
        "sample_rows": sample_rows,
    }


def _build_llm_prompt(schema_payload: Dict[str, Any]) -> str:
    return (
        "You are a senior causal inference scientist configuring an automated Structural Causal Model.\n"
        "Analyze ONLY the dataset schema, summary stats, and 3 sample rows below.\n"
        "Return strict valid JSON (no markdown fences) with this exact structure:\n"
        "{\n"
        '  "primary_outcome": "<exact column name of best outcome KPI>",\n'
        '  "outcome_goal": "minimize" | "maximize",\n'
        '  "outcome_reasoning": "<1-sentence explanation of why this column was chosen as Y>",\n'
        '  "columns": {\n'
        '    "<exact column name>": {\n'
        '      "role": "outcome_kpi" | "controllable_lever" | "exogenous_context" | "sensor_proxy" | "timestamp" | "ignore",\n'
        '      "is_actionable": true | false,\n'
        '      "recommended_goal": "minimize" | "maximize",\n'
        '      "reasoning": "<short 1-sentence tooltip explaining this variable role>"\n'
        "    }\n"
        "  },\n"
        '  "forbidden_edges": [["<source_col>", "<target_col>"], ...]\n'
        "}\n"
        "Rules:\n"
        "1. Classify weather/ambient/environmental/demographic columns as exogenous_context with is_actionable=false.\n"
        "2. Classify passive electronic/metal-oxide sensor proxies (e.g. PT08.S*) as sensor_proxy with is_actionable=false.\n"
        "3. Mark columns with sanitizer_excluded_reason as role='ignore' and is_actionable=false.\n"
        "4. Include physically impossible edges in forbidden_edges: e.g. nothing causes exogenous_context/weather, "
        "and passive sensor readings cannot cause true physical concentrations or ground-truth KPIs.\n"
        "5. Ensure at least one valid non-outcome controllable_lever has is_actionable=true if controllable levers exist.\n\n"
        f"SCHEMA:\n{json.dumps(schema_payload, default=str)}"
    )


def _call_configured_llm(schema_payload: Dict[str, Any], timeout: float = 12.0) -> Optional[Dict[str, Any]]:
    """Call Gemini, OpenAI, or custom OpenAI-compatible LLM if API key is configured."""
    prompt = _build_llm_prompt(schema_payload)

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    custom_url = os.getenv("LLM_API_URL")
    custom_key = os.getenv("LLM_API_KEY")

    try:
        if gemini_key:
            model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent?key={gemini_key}"
            )
            body = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)

        if openai_key or (custom_url and custom_key):
            url = custom_url or "https://api.openai.com/v1/chat/completions"
            key = custom_key or openai_key
            model = os.getenv("LLM_MODEL", "gpt-4o-mini")
            body = {
                "model": model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = raw["choices"][0]["message"]["content"]
            return json.loads(text)
    except Exception:
        return None

    return None


def _heuristic_semantic_profile(
    sanitized_df: pd.DataFrame,
    profile: Dict[str, Any],
    sanitizer_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic domain-agnostic semantic classifier used as zero-config fallback."""
    excluded_map = sanitizer_report.get("auto_excluded", {})
    ts_cols = set(sanitizer_report.get("timestamp_columns", [])) | set(
        profile.get("potential_timestamps", [])
    )
    all_cols = [v["name"] for v in profile.get("variables", [])]
    all_lower = {c.lower().strip() for c in all_cols}
    is_air_quality_like = any("co(gt)" in c or "pt08.s" in c for c in all_lower)

    columns_meta: Dict[str, Dict[str, Any]] = {}
    outcome_candidates: List[Tuple[int, str, str, str]] = []

    for var in profile.get("variables", []):
        name = var["name"]
        inferred_type = var.get("inferred_type", "numeric")

        if name in ts_cols or inferred_type == "datetime":
            columns_meta[name] = {
                "role": "timestamp",
                "is_actionable": False,
                "recommended_goal": "minimize",
                "reasoning": "Temporal index used for chronological ordering and short-gap interpolation.",
            }
            continue

        if name in excluded_map or inferred_type == "identifier" or not var.get("usable_for_causal", True):
            reason = (
                excluded_map[name]["reason"]
                if name in excluded_map
                else "Excluded from causal graph due to data type or quality constraints."
            )
            columns_meta[name] = {
                "role": "ignore",
                "is_actionable": False,
                "recommended_goal": "minimize",
                "reasoning": f"Auto-excluded: {reason}",
            }
            continue

        # Check exogenous context first (weather, ambient conditions, demographics)
        matched_exo = None
        for pat, desc in EXOGENOUS_PATTERNS:
            if pat.search(name):
                matched_exo = desc
                break

        if matched_exo is not None:
            columns_meta[name] = {
                "role": "exogenous_context",
                "is_actionable": False,
                "recommended_goal": "minimize",
                "reasoning": matched_exo,
            }
            continue

        # Check passive sensor proxy patterns
        matched_sensor = None
        for pat, desc in SENSOR_PROXY_PATTERNS:
            if pat.search(name):
                matched_sensor = desc
                break

        if matched_sensor is not None:
            columns_meta[name] = {
                "role": "sensor_proxy",
                "is_actionable": False,
                "recommended_goal": "minimize",
                "reasoning": matched_sensor,
            }
            continue

        # Score outcome KPI candidates
        best_out: Optional[Tuple[int, str, str]] = None
        for pat, score, goal, desc in OUTCOME_PATTERNS:
            if pat.search(name):
                if best_out is None or score > best_out[0]:
                    best_out = (score, goal, desc)
        if best_out is not None:
            outcome_candidates.append((best_out[0], name, best_out[1], best_out[2]))

        # Check controllable lever patterns
        matched_lever = None
        for pat, desc in LEVER_PATTERNS:
            if pat.search(name):
                matched_lever = desc
                break

        if matched_lever is not None:
            columns_meta[name] = {
                "role": "controllable_lever",
                "is_actionable": True,
                "recommended_goal": "minimize",
                "reasoning": matched_lever,
            }
        else:
            # Default valid non-exogenous numeric variable -> controllable lever
            default_desc = (
                "Measured operational variable available as a candidate causal factor and controllable lever."
                if inferred_type in {"numeric", "binary"}
                else "Categorical operational factor encoded for causal modeling."
            )
            columns_meta[name] = {
                "role": "controllable_lever",
                "is_actionable": inferred_type in {"numeric", "binary"},
                "recommended_goal": "minimize",
                "reasoning": default_desc,
            }

    # Select top-ranked outcome_kpi
    primary_outcome: Optional[str] = None
    outcome_goal = "minimize"
    outcome_reasoning = ""

    if outcome_candidates:
        outcome_candidates.sort(key=lambda x: x[0], reverse=True)
        _, primary_outcome, outcome_goal, outcome_reasoning = outcome_candidates[0]
    else:
        # Fallback: pick last valid non-exogenous, non-sensor column
        valid_non_exo = [
            c
            for c, meta in columns_meta.items()
            if meta["role"] in {"controllable_lever", "outcome_kpi"}
        ]
        if valid_non_exo:
            primary_outcome = valid_non_exo[-1]
            outcome_goal = "minimize"
            outcome_reasoning = (
                f"Auto-selected '{primary_outcome}' as the primary target outcome KPI "
                f"(last valid quantitative metric in schema; switch anytime if needed)."
            )

    if primary_outcome and primary_outcome in columns_meta:
        columns_meta[primary_outcome] = {
            "role": "outcome_kpi",
            "is_actionable": False,
            "recommended_goal": outcome_goal,
            "reasoning": outcome_reasoning,
        }

    # Build physically sound forbidden_edges
    forbidden_edges: List[List[str]] = []
    seen_forbidden: Set[Tuple[str, str]] = set()

    def add_forbidden(src: str, tgt: str) -> None:
        if src == tgt or (src, tgt) in seen_forbidden:
            return
        seen_forbidden.add((src, tgt))
        forbidden_edges.append([src, tgt])

    active_cols = [
        c for c, m in columns_meta.items() if m["role"] not in {"timestamp", "ignore"}
    ]
    exo_cols = [c for c in active_cols if columns_meta[c]["role"] == "exogenous_context"]
    sensor_cols = [c for c in active_cols if columns_meta[c]["role"] == "sensor_proxy"]
    lever_cols = [c for c in active_cols if columns_meta[c]["role"] == "controllable_lever"]

    # 1. Nothing can cause exogenous_context (weather, ambient, demographics)
    for exo in exo_cols:
        for src in active_cols:
            if src != exo and columns_meta[src]["role"] != "exogenous_context":
                add_forbidden(src, exo)

    # 2. Passive sensor proxies cannot cause true concentrations, operational levers, or outcome KPIs
    for sensor in sensor_cols:
        if primary_outcome:
            if is_air_quality_like or re.search(r"(pt08|sensor|raw_adc|probe)", sensor, re.I):
                add_forbidden(sensor, primary_outcome)
        for lever in lever_cols:
            if is_air_quality_like or re.search(r"(pt08|sensor|raw_adc|probe)", sensor, re.I):
                add_forbidden(sensor, lever)

    # 3. Outcome KPI cannot cause upstream levers or exogenous context
    if primary_outcome:
        for tgt in active_cols:
            if tgt != primary_outcome:
                add_forbidden(primary_outcome, tgt)

    return {
        "provider": "deterministic_semantic_guardrail",
        "primary_outcome": primary_outcome,
        "outcome_goal": outcome_goal,
        "outcome_reasoning": outcome_reasoning,
        "columns": columns_meta,
        "forbidden_edges": forbidden_edges,
    }


def _validate_and_merge_semantic_result(
    llm_raw: Dict[str, Any],
    fallback: Dict[str, Any],
    sanitizer_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate LLM structured JSON output and enforce hard sanitizer/physical invariants."""
    excluded_set = set(sanitizer_report.get("auto_excluded", {}).keys())
    fallback_cols = fallback["columns"]
    llm_cols = llm_raw.get("columns") if isinstance(llm_raw.get("columns"), dict) else {}

    merged_cols: Dict[str, Dict[str, Any]] = {}
    for col, fb_meta in fallback_cols.items():
        if col in excluded_set:
            merged_cols[col] = fb_meta
            continue
        raw_entry = llm_cols.get(col)
        if isinstance(raw_entry, dict):
            role = str(raw_entry.get("role", fb_meta["role"])).strip()
            if role not in VALID_ROLES:
                role = fb_meta["role"]
            goal = str(raw_entry.get("recommended_goal", fb_meta["recommended_goal"])).strip()
            if goal not in {"minimize", "maximize"}:
                goal = fb_meta["recommended_goal"]
            is_actionable = bool(raw_entry.get("is_actionable", role == "controllable_lever"))
            if role in {"exogenous_context", "sensor_proxy", "timestamp", "ignore", "outcome_kpi"}:
                is_actionable = False
            reasoning = str(raw_entry.get("reasoning") or fb_meta["reasoning"]).strip()
            merged_cols[col] = {
                "role": role,
                "is_actionable": is_actionable,
                "recommended_goal": goal,
                "reasoning": reasoning,
            }
        else:
            merged_cols[col] = fb_meta

    primary_outcome = llm_raw.get("primary_outcome")
    if (
        not isinstance(primary_outcome, str)
        or primary_outcome not in merged_cols
        or merged_cols[primary_outcome]["role"] in {"timestamp", "ignore", "exogenous_context"}
    ):
        primary_outcome = fallback["primary_outcome"]

    outcome_goal = str(llm_raw.get("outcome_goal") or fallback["outcome_goal"]).strip()
    if outcome_goal not in {"minimize", "maximize"}:
        outcome_goal = fallback["outcome_goal"]

    outcome_reasoning = str(
        llm_raw.get("outcome_reasoning") or fallback["outcome_reasoning"]
    ).strip()

    if primary_outcome and primary_outcome in merged_cols:
        merged_cols[primary_outcome]["role"] = "outcome_kpi"
        merged_cols[primary_outcome]["is_actionable"] = False
        merged_cols[primary_outcome]["recommended_goal"] = outcome_goal

    # Merge LLM forbidden edges + mandatory exogenous_context protection
    valid_col_set = set(merged_cols.keys())
    forbidden_set: Set[Tuple[str, str]] = set()
    for pair in llm_raw.get("forbidden_edges") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            src, tgt = str(pair[0]), str(pair[1])
            if src in valid_col_set and tgt in valid_col_set and src != tgt:
                forbidden_set.add((src, tgt))
    for pair in fallback.get("forbidden_edges") or []:
        src, tgt = pair[0], pair[1]
        if src in valid_col_set and tgt in valid_col_set and src != tgt:
            # Always keep exogenous_context protection
            if merged_cols[tgt]["role"] == "exogenous_context":
                forbidden_set.add((src, tgt))

    return {
        "provider": "llm",
        "primary_outcome": primary_outcome,
        "outcome_goal": outcome_goal,
        "outcome_reasoning": outcome_reasoning,
        "columns": merged_cols,
        "forbidden_edges": [[u, v] for u, v in sorted(forbidden_set)],
    }


def generate_semantic_profile(
    sanitized_df: pd.DataFrame,
    profile: Dict[str, Any],
    sanitizer_report: Dict[str, Any],
    llm_callable: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Classify every column via configured LLM (structured JSON) with deterministic fallback."""
    fallback = _heuristic_semantic_profile(sanitized_df, profile, sanitizer_report)
    schema_payload = build_llm_schema_payload(sanitized_df, profile, sanitizer_report)

    caller = llm_callable if llm_callable is not None else _call_configured_llm
    llm_raw = caller(schema_payload)

    if isinstance(llm_raw, dict) and llm_raw.get("columns"):
        result = _validate_and_merge_semantic_result(llm_raw, fallback, sanitizer_report)
    else:
        result = fallback

    result["schema_sent_to_llm"] = {
        "n_columns": len(schema_payload["columns"]),
        "n_sample_rows": len(schema_payload["sample_rows"]),
    }
    return result


def select_top_features_by_mi(
    sanitized_df: pd.DataFrame,
    outcome: Optional[str],
    candidate_columns: List[str],
    max_features: int = 12,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, float]]:
    """Rank candidate features by mutual information with outcome Y and cap to max_features."""
    if not outcome or outcome not in sanitized_df.columns:
        return candidate_columns[: max_features + 1], {}

    predictors = [c for c in candidate_columns if c != outcome and c in sanitized_df.columns]
    if not predictors:
        return [outcome], {}

    work_cols = predictors + [outcome]
    sub = sanitized_df[work_cols].copy()

    # Coerce to numeric (encoding low-cardinality strings cleanly for MI scoring)
    for c in work_cols:
        if not pd.api.types.is_numeric_dtype(sub[c]):
            sub[c] = sub[c].astype("category").cat.codes.replace(-1, np.nan).astype(float)
        else:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")

    # Fill temporary medians for MI ranking only
    y = sub[outcome]
    valid_mask = y.notna()
    sub = sub.loc[valid_mask]
    if len(sub) < 10:
        selected = predictors[:max_features] + [outcome]
        return selected, {}

    X_cols = []
    X_arrays = []
    for c in predictors:
        col_vals = sub[c].fillna(float(sub[c].median()) if sub[c].notna().any() else 0.0)
        if float(col_vals.std(ddof=0)) > 1e-10:
            X_cols.append(c)
            X_arrays.append(col_vals.to_numpy(dtype=float))

    if not X_cols:
        return [outcome], {}

    X_mat = np.column_stack(X_arrays)
    y_vec = sub[outcome].to_numpy(dtype=float)

    try:
        mi_vals = mutual_info_regression(X_mat, y_vec, random_state=seed)
        mi_scores = {X_cols[i]: round(float(mi_vals[i]), 4) for i in range(len(X_cols))}
    except Exception:
        # Fallback to absolute correlation
        mi_scores = {}
        for i, c in enumerate(X_cols):
            r = np.corrcoef(X_arrays[i], y_vec)[0, 1]
            mi_scores[c] = round(float(abs(r)) if not np.isnan(r) else 0.0, 4)

    ranked = sorted(X_cols, key=lambda c: mi_scores.get(c, 0.0), reverse=True)
    selected = ranked[:max_features] + [outcome]
    return selected, mi_scores
