"""Universal, domain-agnostic dataset sanitizer for CausalTwin.

Runs automatically on raw uploaded CSV/TSV/Excel bytes before profiling or
causal discovery:
1. Delimiter auto-detection (';', ',', '\\t', '|') & European comma-decimal casting.
2. Repeated extreme sentinel-value masking (e.g. -200, -99, -999, 99999, >5 IQR).
3. High-missing (>40%), zero-variance, and identifier column pruning.
4. Pairwise collinearity pruning (|r| > 0.95) keeping the primary feature.
5. Chronological sorting + short-gap linear interpolation (limit=3) for time series.
"""

from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.utils.preprocessing import _read_xlsx_fallback


EURO_DECIMAL_STRICT_RE = re.compile(r"^-?\d+,\d+$")
EURO_NUMBER_RE = re.compile(r"^-?\d+(?:,\d+)?$")

KNOWN_SENTINELS = {
    -200.0,
    -99.0,
    -999.0,
    -9999.0,
    -99999.0,
    -999999.0,
    9999.0,
    99999.0,
    999999.0,
}

ID_NAME_TOKENS = {"id", "uuid", "guid", "serial", "record_id", "row_id", "index", "key"}
TIMESTAMP_NAME_TOKENS = ("timestamp", "datetime", "date", "time", "created_at", "recorded_at")


def _decode_bytes(content: bytes) -> Tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace"), "latin-1"


def detect_csv_delimiter(text: str) -> str:
    """Detect the dominant CSV delimiter among ';', ',', '\\t', '|'."""
    lines = [ln for ln in text.splitlines()[:30] if ln.strip()]
    if not lines:
        return ","

    candidates = [";", ",", "\t", "|"]
    best_delim = ","
    best_score = -1.0

    for delim in candidates:
        counts = [ln.count(delim) for ln in lines]
        header_cnt = counts[0]
        if header_cnt <= 0:
            continue
        # Consistency: fraction of sampled rows matching header delimiter count
        consistent = sum(1 for c in counts[1:] if c == header_cnt) / max(1, len(counts) - 1)
        # Prefer semicolon over comma when semicolon has consistent column counts
        # (critical for European CSVs where decimal commas inflate ',' counts irregularly).
        score = header_cnt * (0.25 + consistent)
        if consistent >= 0.85:
            score += 100.0 + header_cnt
        if score > best_score:
            best_score = score
            best_delim = delim

    return best_delim


def _convert_european_decimals(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Detect and cast European comma-decimal string columns to float."""
    converted_cols: List[str] = []
    out = df.copy()

    for col in out.columns:
        series = out[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        non_null = series.dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if len(non_null) < 3:
            continue

        strict_ratio = float(non_null.str.match(EURO_DECIMAL_STRICT_RE).mean())
        mixed_ratio = float(non_null.str.match(EURO_NUMBER_RE).mean())
        has_comma_decimal = bool(non_null.str.match(EURO_DECIMAL_STRICT_RE).any())

        # Strict rule (>80% comma-decimals) OR mixed numeric strings (>80% integers + comma-decimals,
        # e.g. UCI Air Quality CO(GT) having '2,6', '2,2', and integer sentinels '-200').
        if strict_ratio > 0.80 or (mixed_ratio > 0.80 and has_comma_decimal):
            cleaned = (
                series.astype(str)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan})
                .str.replace(",", ".", regex=False)
            )
            casted = pd.to_numeric(cleaned, errors="coerce")
            if casted.notna().mean() >= 0.5 * (len(non_null) / max(1, len(series))):
                out[col] = casted
                converted_cols.append(col)
        else:
            # Also handle clean standard dot-decimal numbers stored as strings
            coerced = pd.to_numeric(non_null, errors="coerce")
            if coerced.notna().mean() > 0.90:
                out[col] = pd.to_numeric(
                    series.astype(str).str.strip().replace({"": np.nan}),
                    errors="coerce",
                )

    return out, converted_cols


def _mask_sentinel_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[Dict[str, Any]]]]:
    """Mask repeated extreme placeholder/sentinel values (e.g. -200, -999, >5 IQR) as NaN."""
    out = df.copy()
    masked_report: Dict[str, List[Dict[str, Any]]] = {}

    for col in out.columns:
        series = out[col]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue

        vals = pd.to_numeric(series, errors="coerce")
        valid = vals.dropna()
        if len(valid) < 10:
            continue

        col_masked: List[Dict[str, Any]] = []
        mask = pd.Series(False, index=vals.index)

        # Pass 1: Check known placeholder sentinels (handles cases like NMHC(GT)
        # where -200 is ~90% of rows and would otherwise dominate the raw median/IQR).
        value_counts = valid.value_counts()
        for sentinel in KNOWN_SENTINELS:
            cnt = int(value_counts.get(sentinel, 0))
            if cnt < 2:
                continue
            others = valid[valid != sentinel]
            if len(others) < 5:
                # Nearly entire column is a known sentinel like -200
                if sentinel <= -99.0 or sentinel >= 9999.0:
                    mask |= vals == sentinel
                    col_masked.append({"value": float(sentinel), "count": cnt})
                continue

            q25, med, q75 = np.quantile(others, [0.25, 0.50, 0.75])
            iqr = float(q75 - q25)
            std_other = float(np.std(others))
            scale = iqr if iqr > 1e-9 else (std_other if std_other > 1e-9 else 1.0)
            dist = abs(float(sentinel) - float(med))
            is_far = dist > 5.0 * scale
            # Also catch negative sentinels (<= -99) inside strictly non-negative physical columns
            neg_in_nonneg = sentinel <= -99.0 and float(others.min()) >= -1e-6 and float(med) >= 0.0
            if is_far or neg_in_nonneg:
                mask |= vals == sentinel
                col_masked.append({"value": float(sentinel), "count": cnt})

        # Pass 2: General repeated extreme outlier sentinel check (>5 IQR from median,
        # appearing multiple times at the exact boundary of remaining valid values).
        rem = vals[~mask].dropna()
        if len(rem) >= 15:
            q25, med, q75 = np.quantile(rem, [0.25, 0.50, 0.75])
            iqr = float(q75 - q25)
            if iqr > 1e-9:
                rem_counts = rem.value_counts()
                for extreme_val in (float(rem.min()), float(rem.max())):
                    cnt = int(rem_counts.get(extreme_val, 0))
                    if cnt >= 3 and (cnt / len(rem)) >= 0.01:
                        if abs(extreme_val - float(med)) > 5.0 * iqr:
                            # Guard against legitimate quantized bounds by checking a clear gap
                            others_rem = rem[rem != extreme_val]
                            if len(others_rem) >= 5:
                                gap = (
                                    float(others_rem.min()) - extreme_val
                                    if extreme_val < float(med)
                                    else extreme_val - float(others_rem.max())
                                )
                                if gap > 2.0 * iqr:
                                    mask |= vals == extreme_val
                                    col_masked.append({"value": extreme_val, "count": cnt})

        if mask.any():
            vals = vals.mask(mask, np.nan)
            out[col] = vals
            masked_report[col] = col_masked

    return out, masked_report


def _is_timestamp_column(col_name: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    lower = col_name.lower().strip()
    sample = series.dropna().astype(str).str.strip().head(40)
    if sample.empty:
        return False
    # Handle European HH.MM.SS time strings (e.g. UCI Air Quality Time='18.00.00')
    if lower == "time" or lower.endswith("_time"):
        if sample.str.match(r"^\d{1,2}[:.]\d{2}(?:[:.]\d{2})?$").mean() > 0.85:
            return True
    if any(tok in lower for tok in TIMESTAMP_NAME_TOKENS):
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=True)
        if parsed.notna().mean() > 0.80:
            return True
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    if parsed.notna().mean() > 0.85 and sample.str.contains(r"[-/:T]", regex=True).mean() > 0.70:
        return True
    return False


def _is_identifier_column(col_name: str, series: pd.Series, n_rows: int) -> bool:
    clean_name = re.sub(r"[^a-z0-9_]", "_", col_name.lower().strip())
    non_null = series.dropna()
    if non_null.empty:
        return False
    unique_ratio = float(non_null.nunique()) / max(1, len(non_null))
    if clean_name in ID_NAME_TOKENS or clean_name.endswith("_id") or "uuid" in clean_name:
        if unique_ratio > 0.85:
            return True
    if not pd.api.types.is_numeric_dtype(series) and unique_ratio > 0.95 and n_rows >= 20:
        return True
    return False


OUTCOME_PROTECT_RE = re.compile(
    r"(failure|risk|defect|fault|co\s*\(gt\)|aqi|pm2\.?5|latency|p99|churn|conversion|revenue|profit|yield|outcome|target)",
    re.I,
)


def _detect_collinear_twins(
    df: pd.DataFrame,
    numeric_candidates: List[str],
    threshold: float = 0.95,
) -> Dict[str, Dict[str, Any]]:
    """Find redundant collinear feature pairs (|r| > threshold) and flag the secondary twin.

    Never prunes a likely primary outcome KPI against an explanatory predictor.
    """
    if len(numeric_candidates) < 2:
        return {}

    sub = df[numeric_candidates].apply(pd.to_numeric, errors="coerce")
    corr = sub.corr(method="pearson").abs()
    missing_rates = {c: float(sub[c].isna().mean()) for c in numeric_candidates}

    pruned: Dict[str, Dict[str, Any]] = {}
    cols = list(numeric_candidates)

    for i in range(len(cols)):
        c1 = cols[i]
        if c1 in pruned:
            continue
        for j in range(i + 1, len(cols)):
            c2 = cols[j]
            if c2 in pruned:
                continue
            r_val = corr.loc[c1, c2]
            if pd.isna(r_val) or float(r_val) <= threshold:
                continue

            # Never drop an apparent outcome KPI because a strong predictor correlates with it
            c1_out = bool(OUTCOME_PROTECT_RE.search(c1))
            c2_out = bool(OUTCOME_PROTECT_RE.search(c2))
            if c1_out != c2_out:
                continue

            # Keep the primary column: prefer lower missingness; tie-break by canonical
            # preference (e.g. RH over AH, earlier column order).
            m1, m2 = missing_rates[c1], missing_rates[c2]
            c1_lower, c2_lower = c1.lower(), c2.lower()
            if abs(m1 - m2) > 0.02:
                primary, redundant = (c1, c2) if m1 < m2 else (c2, c1)
            elif c2_lower in {"rh", "relative_humidity"} and c1_lower in {"ah", "absolute_humidity"}:
                primary, redundant = c2, c1
            elif c1_lower in {"rh", "relative_humidity"} and c2_lower in {"ah", "absolute_humidity"}:
                primary, redundant = c1, c2
            else:
                primary, redundant = c1, c2

            pruned[redundant] = {
                "primary": primary,
                "correlation": round(float(r_val), 4),
                "reason": f"Collinear with '{primary}' (|r| = {float(r_val):.2f} > {threshold:.2f}).",
            }

    return pruned


def build_chronological_sort_key(
    df: pd.DataFrame,
    timestamp_col: Optional[str] = None,
) -> Optional[pd.Series]:
    """Parse timestamp (or Date + Time pair like UCI Air Quality) into a datetime Series."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    if "date" in cols_lower and "time" in cols_lower:
        d_col = cols_lower["date"]
        t_col = cols_lower["time"]
        combined = (
            df[d_col].astype(str).str.strip()
            + " "
            + df[t_col].astype(str).str.strip().str.replace(".", ":", regex=False)
        )
        parsed = pd.to_datetime(combined, errors="coerce", dayfirst=True, format="mixed")
        if parsed.notna().mean() > 0.70:
            return parsed

    if timestamp_col and timestamp_col in df.columns:
        parsed = pd.to_datetime(
            df[timestamp_col].astype(str).str.strip().str.replace(".", ":", regex=False),
            errors="coerce",
            dayfirst=True,
            format="mixed",
        )
        if parsed.notna().mean() > 0.70:
            return parsed

    return None


def sanitize_dataframe(
    df: pd.DataFrame,
    delimiter: Optional[str] = None,
    collinearity_threshold: float = 0.95,
    max_missing_ratio: float = 0.40,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full sanitization on an already-parsed DataFrame."""
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    # Drop completely empty columns (e.g. trailing ';;' Unnamed columns) & empty rows
    unnamed_empty = [
        c for c in work.columns if c.startswith("Unnamed:") and work[c].dropna().empty
    ]
    if unnamed_empty:
        work = work.drop(columns=unnamed_empty)
    work = work.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if work.empty:
        raise ValueError("Uploaded dataset is empty after removing blank rows/columns.")

    # 1. European comma-decimal conversion
    work, euro_converted = _convert_european_decimals(work)

    # 2. Sentinel value masking (-200, -999, >5 IQR repeated placeholders -> NaN)
    work, sentinels_masked = _mask_sentinel_values(work)

    n_rows = len(work)
    timestamp_cols: List[str] = []
    auto_excluded: Dict[str, Dict[str, Any]] = {}
    numeric_candidates: List[str] = []
    categorical_candidates: List[str] = []

    # 3. High-missing (>40%), zero-variance, timestamp, and ID pruning
    for col in work.columns:
        series = work[col]
        missing_ratio = float(series.isna().mean())
        non_null = series.dropna()
        n_unique = int(non_null.nunique())

        if _is_timestamp_column(col, series):
            timestamp_cols.append(col)
            continue

        if missing_ratio > max_missing_ratio:
            auto_excluded[col] = {
                "category": "high_missing",
                "reason": f"{missing_ratio * 100:.1f}% missing values (exceeds {int(max_missing_ratio * 100)}% threshold).",
            }
            continue

        if _is_identifier_column(col, series, n_rows):
            auto_excluded[col] = {
                "category": "identifier",
                "reason": "High-cardinality identifier / ID column.",
            }
            continue

        if n_unique < 2:
            auto_excluded[col] = {
                "category": "zero_variance",
                "reason": "Zero variance (fewer than 2 unique values).",
            }
            continue

        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            std_val = float(pd.to_numeric(series, errors="coerce").std(ddof=0))
            if np.isnan(std_val) or std_val < 1e-10:
                auto_excluded[col] = {
                    "category": "zero_variance",
                    "reason": "Zero variance after cleaning.",
                }
                continue
            numeric_candidates.append(col)
        else:
            if n_unique <= 15:
                categorical_candidates.append(col)
            else:
                auto_excluded[col] = {
                    "category": "high_cardinality",
                    "reason": f"High-cardinality text column ({n_unique} unique values).",
                }

    # 4. Pairwise collinearity pruning (|r| > 0.95)
    collinear_pruned = _detect_collinear_twins(
        work, numeric_candidates, threshold=collinearity_threshold
    )
    for col, info in collinear_pruned.items():
        auto_excluded[col] = {
            "category": "collinear",
            "primary": info["primary"],
            "correlation": info["correlation"],
            "reason": info["reason"],
        }

    recommended_candidates = [
        c for c in (numeric_candidates + categorical_candidates) if c not in collinear_pruned
    ]

    summary_notes: List[str] = []
    if delimiter and delimiter != ",":
        summary_notes.append(f"Auto-detected '{delimiter}' delimiter.")
    if euro_converted:
        summary_notes.append(
            f"Converted European comma-decimals to float in {len(euro_converted)} column(s)."
        )
    if sentinels_masked:
        total_masked = sum(
            item["count"] for items in sentinels_masked.values() for item in items
        )
        summary_notes.append(
            f"Masked {total_masked:,} sentinel placeholder values as NaN across {len(sentinels_masked)} column(s)."
        )
    high_missing_cols = [c for c, v in auto_excluded.items() if v["category"] == "high_missing"]
    if high_missing_cols:
        summary_notes.append(
            f"Auto-excluded {len(high_missing_cols)} high-missing column(s) (>40% missing): {', '.join(high_missing_cols)}."
        )
    if collinear_pruned:
        pairs_txt = ", ".join(
            f"{c} (twin of {v['primary']}, |r|={v['correlation']:.2f})"
            for c, v in collinear_pruned.items()
        )
        summary_notes.append(f"Auto-unchecked collinear duplicate(s): {pairs_txt}.")

    report: Dict[str, Any] = {
        "detected_delimiter": delimiter,
        "european_decimal_columns": euro_converted,
        "sentinels_masked": sentinels_masked,
        "timestamp_columns": timestamp_cols,
        "auto_excluded": auto_excluded,
        "collinear_pruned": collinear_pruned,
        "recommended_candidates": recommended_candidates,
        "summary_notes": summary_notes,
    }
    return work, report


def sanitize_uploaded_file(
    filename: str,
    content: bytes,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse and sanitize raw CSV, TSV, or Excel upload bytes automatically."""
    lower = filename.lower()
    detected_delim: Optional[str] = None

    if lower.endswith(".csv"):
        text, _ = _decode_bytes(content)
        detected_delim = detect_csv_delimiter(text)
        df = pd.read_csv(
            io.StringIO(text),
            sep=detected_delim,
            low_memory=False,
            na_values=["", "NA", "N/A", "null", "NULL", "None", "?"],
        )
    elif lower.endswith(".tsv"):
        text, _ = _decode_bytes(content)
        detected_delim = "\t"
        df = pd.read_csv(
            io.StringIO(text),
            sep="\t",
            low_memory=False,
            na_values=["", "NA", "N/A", "null", "NULL", "None", "?"],
        )
    elif lower.endswith(".xlsx") or lower.endswith(".xls"):
        try:
            df = pd.read_excel(io.BytesIO(content))
        except Exception as exc:
            if lower.endswith(".xlsx"):
                df = _read_xlsx_fallback(content)
            else:
                raise ValueError(
                    f"Legacy .xls files require xlrd/openpyxl ({exc}). Please upload .xlsx or .csv."
                ) from exc
    else:
        raise ValueError("Unsupported file format. Please upload a .csv, .tsv, or .xlsx file.")

    return sanitize_dataframe(df, delimiter=detected_delim)


def prepare_causal_fitting_dataframe(
    sanitized_df: pd.DataFrame,
    selected_variables: List[str],
    timestamp_col: Optional[str] = None,
    interp_limit: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Prepare a complete numeric matrix for causal discovery & SCM fitting.

    - If a valid timestamp exists, sorts chronologically and linearly interpolates
      short gaps (limit=3), then drops remaining NaN rows.
    - Encodes low-cardinality categorical/boolean columns.
    - Falls back cleanly to median imputation only if dropping NaNs would leave
      fewer than 20 rows.
    """
    working = sanitized_df.copy()
    sort_key = build_chronological_sort_key(working, timestamp_col=timestamp_col)
    is_time_series = sort_key is not None
    if is_time_series:
        working = (
            working.assign(_ct_ts=sort_key)
            .sort_values("_ct_ts", kind="mergesort")
            .drop(columns=["_ct_ts"])
            .reset_index(drop=True)
        )

    ts_cols_set = {timestamp_col} if timestamp_col else set()
    clean_cols: Dict[str, pd.Series] = {}
    encoding_map: Dict[str, Dict[str, Any]] = {}
    dropped_columns: List[Dict[str, str]] = []
    interpolated_counts: Dict[str, int] = {}
    imputed_counts: Dict[str, int] = {}

    for col in selected_variables:
        if col not in working.columns or col in ts_cols_set:
            continue
        series = working[col]
        missing_ratio = float(series.isna().mean())
        if missing_ratio > 0.65:
            dropped_columns.append(
                {"column": col, "reason": f"Excessive missing values ({missing_ratio:.0%})."}
            )
            continue

        if pd.api.types.is_bool_dtype(series):
            num_series = series.astype(float)
            encoding_map[col] = {"type": "binary", "mapping": {"False": 0, "True": 1}}
        elif pd.api.types.is_numeric_dtype(series):
            num_series = pd.to_numeric(series, errors="coerce")
        else:
            coerced = pd.to_numeric(series, errors="coerce")
            if coerced.notna().mean() > 0.85:
                num_series = coerced
            else:
                n_unique = int(series.dropna().nunique())
                if n_unique < 2:
                    dropped_columns.append(
                        {"column": col, "reason": "Constant column (fewer than 2 unique values)."}
                    )
                    continue
                if n_unique > 15:
                    dropped_columns.append(
                        {
                            "column": col,
                            "reason": f"High-cardinality text ({n_unique} unique values).",
                        }
                    )
                    continue
                cat = series.astype("category")
                codes = cat.cat.codes.replace(-1, np.nan).astype(float)
                mapping = {str(label): int(code) for code, label in enumerate(cat.cat.categories)}
                encoding_map[col] = {"type": "categorical_code", "mapping": mapping}
                num_series = codes

        # Time-series linear interpolation of short gaps (limit=3)
        if is_time_series and num_series.isna().any() and col not in encoding_map:
            before_na = int(num_series.isna().sum())
            num_series = num_series.interpolate(
                method="linear", limit=interp_limit, limit_area="inside"
            )
            filled = before_na - int(num_series.isna().sum())
            if filled > 0:
                interpolated_counts[col] = filled

        clean_cols[col] = num_series.reset_index(drop=True)

    frame = pd.DataFrame(clean_cols)
    rows_before = len(frame)
    dropped_na_rows = 0

    if not frame.empty and frame.isna().any().any():
        complete = frame.dropna(axis=0, how="any")
        if len(complete) >= max(20, int(0.35 * rows_before)):
            dropped_na_rows = rows_before - len(complete)
            frame = complete.reset_index(drop=True)
        else:
            # Fallback if dropping NaNs leaves too few observations
            for col in list(frame.columns):
                na_cnt = int(frame[col].isna().sum())
                if na_cnt > 0:
                    frame[col] = frame[col].fillna(float(frame[col].median()))
                    imputed_counts[col] = na_cnt

    # Drop any column that became zero-variance after row filtering
    for col in list(frame.columns):
        if float(frame[col].std(ddof=0)) < 1e-10:
            frame = frame.drop(columns=[col])
            dropped_columns.append({"column": col, "reason": "Zero variance after cleaning."})

    prep_info = {
        "used_columns": list(frame.columns),
        "n_rows": int(len(frame)),
        "rows_before_dropna": int(rows_before),
        "dropped_na_rows": int(dropped_na_rows),
        "time_series_sorted": is_time_series,
        "interpolated_counts": interpolated_counts,
        "encoding_map": encoding_map,
        "dropped_columns": dropped_columns,
        "imputed_counts": imputed_counts,
    }
    return frame, prep_info
