"""General-purpose dataset profiler for CausalTwin.

Profiles any uploaded CSV/Excel dataset or the synthetic demonstration dataset:
- Variable types, distributions, missingness
- Potential timestamp detection
- Potential outcome and treatment suggestions (without assuming a failure column)
- Honest causal identifiability & data quality diagnostics
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


OUTCOME_STRONG_KEYWORDS = [
    "failure_risk",
    "failure risk",
    "failure",
    "defect",
    "fault",
    "downtime",
    "churn",
    "risk",
    "outcome",
    "target",
    "label",
    "fraud",
    "default",
    "mortality",
    "readmission",
    "error_rate",
    "error rate",
    "latency",
    "delay",
    "scrap",
    "yield",
    "conversion",
    "revenue",
    "profit",
    "cost",
    "loss",
]

MINIMIZE_KEYWORDS = [
    "failure",
    "risk",
    "defect",
    "fault",
    "error",
    "loss",
    "cost",
    "latency",
    "delay",
    "churn",
    "fraud",
    "default",
    "downtime",
    "scrap",
    "mortality",
    "readmission",
]

MAXIMIZE_KEYWORDS = [
    "yield",
    "conversion",
    "revenue",
    "profit",
    "throughput",
    "efficiency",
    "accuracy",
    "retention",
    "uptime",
    "score",
    "quality",
]

TIMESTAMP_KEYWORDS = ["timestamp", "time", "date", "datetime", "created_at", "recorded_at", "period"]
ID_KEYWORDS = ["id", "uuid", "guid", "index", "serial", "key", "record_id", "row_id"]


def _looks_like_timestamp(col_name: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    lower = col_name.lower().strip()
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    # Check if string values parse cleanly as datetimes
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    parse_rate = float(parsed.notna().mean())
    if parse_rate >= 0.85:
        # Guard against pure numeric strings being parsed weirdly
        has_date_sep = sample.str.contains(r"[-/:T]", regex=True).mean() > 0.7
        if has_date_sep or any(k in lower for k in TIMESTAMP_KEYWORDS):
            return True
    return False


def _looks_like_identifier(col_name: str, series: pd.Series, n_rows: int) -> bool:
    lower = re.sub(r"[^a-z0-9_]", "_", col_name.lower().strip())
    unique_ratio = float(series.dropna().nunique()) / max(1, n_rows)
    if lower in ID_KEYWORDS or lower.endswith("_id"):
        if unique_ratio > 0.85:
            return True
    if not pd.api.types.is_numeric_dtype(series) and unique_ratio > 0.95 and n_rows >= 20:
        return True
    return False


def profile_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    synthetic_metadata: Optional[Dict[str, Any]] = None,
    sanitizer_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Produce a comprehensive, dataset-agnostic profile for CausalTwin Step 1."""
    n_rows, n_cols = df.shape
    variables: List[Dict[str, Any]] = []
    potential_timestamps: List[str] = []
    usable_numeric: List[str] = []
    usable_categorical: List[str] = []
    identifier_cols: List[str] = []
    excluded_map = (sanitizer_report or {}).get("auto_excluded", {})
    sanitizer_ts = set((sanitizer_report or {}).get("timestamp_columns", []))

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(100.0 * missing_count / max(1, n_rows), 2)
        n_unique = int(series.dropna().nunique())

        inferred_type = "categorical"
        stats: Dict[str, Any] = {}

        if col in sanitizer_ts or _looks_like_timestamp(col, series):
            inferred_type = "datetime"
            potential_timestamps.append(col)
            sample_vals = series.dropna().astype(str)
            if not sample_vals.empty:
                stats = {
                    "start": str(sample_vals.iloc[0]),
                    "end": str(sample_vals.iloc[-1]),
                }
        elif _looks_like_identifier(col, series, n_rows):
            inferred_type = "identifier"
            identifier_cols.append(col)
        elif pd.api.types.is_bool_dtype(series):
            inferred_type = "binary"
            if missing_pct <= 40.0 and n_unique >= 2:
                usable_numeric.append(col)
            num_s = series.dropna().astype(float)
            stats = {
                "mean": round(float(num_s.mean()), 4) if not num_s.empty else None,
                "min": 0.0,
                "max": 1.0,
            }
        elif pd.api.types.is_numeric_dtype(series):
            num_s = pd.to_numeric(series, errors="coerce").dropna()
            if n_unique <= 2:
                inferred_type = "binary"
            else:
                inferred_type = "numeric"
            if n_unique >= 2 and missing_pct <= 40.0:
                usable_numeric.append(col)
            if not num_s.empty:
                stats = {
                    "min": round(float(num_s.min()), 4),
                    "max": round(float(num_s.max()), 4),
                    "mean": round(float(num_s.mean()), 4),
                    "std": round(float(num_s.std(ddof=0)), 4),
                    "p05": round(float(num_s.quantile(0.05)), 4),
                    "p50": round(float(num_s.quantile(0.50)), 4),
                    "p95": round(float(num_s.quantile(0.95)), 4),
                }
        else:
            # Check numeric-as-string
            coerced = pd.to_numeric(series, errors="coerce")
            if coerced.notna().mean() > 0.85 and coerced.dropna().nunique() >= 2:
                inferred_type = "numeric"
                num_s = coerced.dropna()
                if missing_pct <= 40.0:
                    usable_numeric.append(col)
                stats = {
                    "min": round(float(num_s.min()), 4),
                    "max": round(float(num_s.max()), 4),
                    "mean": round(float(num_s.mean()), 4),
                    "std": round(float(num_s.std(ddof=0)), 4),
                    "p05": round(float(num_s.quantile(0.05)), 4),
                    "p50": round(float(num_s.quantile(0.50)), 4),
                    "p95": round(float(num_s.quantile(0.95)), 4),
                }
            else:
                inferred_type = "categorical"
                if 2 <= n_unique <= 15 and missing_pct <= 40.0:
                    usable_categorical.append(col)
                top_vals = series.dropna().astype(str).value_counts().head(5).to_dict()
                stats = {"top_values": top_vals}

        excl = excluded_map.get(col)
        variables.append(
            {
                "name": col,
                "inferred_type": inferred_type,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "n_unique": n_unique,
                "usable_for_causal": (col in usable_numeric or col in usable_categorical)
                and (not excl or excl.get("category") == "collinear"),
                "auto_excluded": bool(excl),
                "excluded_category": excl.get("category") if excl else None,
                "excluded_reason": excl.get("reason") if excl else None,
                "stats": stats,
            }
        )

    usable_all = usable_numeric + usable_categorical

    # Suggest potential outcome without assuming a failure column exists
    suggested_outcome: Optional[str] = None
    outcome_confidence: str = "low"
    outcome_goal: str = "minimize"

    if synthetic_metadata and synthetic_metadata.get("default_outcome") in usable_all:
        suggested_outcome = synthetic_metadata["default_outcome"]
        outcome_confidence = "high"
        outcome_goal = synthetic_metadata.get("outcome_goal", "minimize")
    else:
        best_score = 0
        for col in usable_all:
            lower = col.lower().strip()
            score = 0
            for kw in OUTCOME_STRONG_KEYWORDS:
                if lower == kw:
                    score = max(score, 10)
                elif kw in lower:
                    score = max(score, 6)
            if score > best_score:
                best_score = score
                suggested_outcome = col

        if best_score >= 6:
            outcome_confidence = "medium"
            lower_out = (suggested_outcome or "").lower()
            if any(k in lower_out for k in MAXIMIZE_KEYWORDS) and not any(
                k in lower_out for k in MINIMIZE_KEYWORDS
            ):
                outcome_goal = "maximize"
            else:
                outcome_goal = "minimize"
        else:
            # Do not pretend we know the outcome — default to last usable numeric
            # as a tentative suggestion and explicitly require user confirmation.
            suggested_outcome = usable_numeric[-1] if usable_numeric else (usable_all[-1] if usable_all else None)
            outcome_confidence = "low"
            outcome_goal = "minimize"

    needs_confirmation = outcome_confidence != "high"

    suggested_timestamp: Optional[str] = (
        synthetic_metadata.get("default_timestamp")
        if synthetic_metadata and synthetic_metadata.get("default_timestamp") in df.columns
        else (potential_timestamps[0] if potential_timestamps else None)
    )

    potential_treatments = [col for col in usable_all if col != suggested_outcome]

    # Honest data quality & causal readiness warnings
    warnings: List[str] = []
    if n_rows < 50:
        warnings.append(
            f"Small sample size ({n_rows} rows). Observational causal discovery has high uncertainty below ~100 rows."
        )
    if len(usable_all) < 2:
        warnings.append(
            "Fewer than 2 usable non-constant numeric/low-cardinality columns detected. Causal graph discovery cannot run."
        )
    elif n_rows < 10 * len(usable_all):
        warnings.append(
            f"Low samples-to-variables ratio ({n_rows} rows for {len(usable_all)} variables). Edge orientation stability may be limited."
        )
    total_missing = int(df.isna().sum().sum())
    if total_missing > 0:
        warnings.append(
            f"Dataset contains {total_missing} missing cells. Median/mode imputation will be applied prior to causal estimation."
        )
    if usable_categorical:
        warnings.append(
            f"Categorical variables ({', '.join(usable_categorical)}) will be numerically encoded; interpret linear structural coefficients cautiously."
        )
    if needs_confirmation:
        warnings.append(
            "Outcome variable could not be conclusively identified from column semantics alone. Please confirm your target outcome, relevant variables, and optimization direction."
        )

    # Preview first 6 rows safely for inspection
    preview_df = df.head(6).replace({np.nan: None})
    preview_rows = preview_df.to_dict(orient="records")

    return {
        "dataset_name": dataset_name,
        "n_rows": int(n_rows),
        "n_columns": int(n_cols),
        "total_missing_cells": total_missing,
        "missing_cell_pct": round(100.0 * total_missing / max(1, n_rows * n_cols), 2),
        "is_synthetic_demo": bool(synthetic_metadata and synthetic_metadata.get("is_synthetic_demo")),
        "variables": variables,
        "usable_variables": usable_all,
        "potential_timestamps": potential_timestamps,
        "suggested_timestamp": suggested_timestamp,
        "suggested_outcome": suggested_outcome,
        "outcome_confidence": outcome_confidence,
        "outcome_goal": outcome_goal,
        "needs_confirmation": needs_confirmation,
        "potential_treatments": potential_treatments,
        "identifier_columns": identifier_cols,
        "warnings": warnings,
        "causal_ready": len(usable_all) >= 2 and n_rows >= 15,
        "preview": preview_rows,
        "synthetic_metadata": synthetic_metadata,
    }
