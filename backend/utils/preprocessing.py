"""Dataset ingestion and preprocessing utilities.

Supports CSV, TSV, and Excel (.xlsx) files without relying on dataset-specific
column names, and prepares clean numerical matrices for causal discovery & SCM.
"""

from __future__ import annotations

import io
import zipfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _read_xlsx_fallback(content: bytes) -> pd.DataFrame:
    """Minimal stdlib .xlsx reader fallback when openpyxl is not installed."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        sheet_candidates = sorted(
            [
                name
                for name in zf.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            ]
        )
        if not sheet_candidates:
            raise ValueError("No worksheets found in the uploaded Excel file.")

        sheet_root = ET.fromstring(zf.read(sheet_candidates[0]))
        rows_data: List[Dict[int, Any]] = []
        max_col = 0

        def col_ref_to_idx(ref: str) -> int:
            letters = "".join(ch for ch in ref if ch.isalpha()).upper()
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch) - ord("A") + 1)
            return idx - 1

        for row_el in sheet_root.findall(".//main:sheetData/main:row", ns):
            row_dict: Dict[int, Any] = {}
            for cell in row_el.findall("main:c", ns):
                ref = cell.attrib.get("r", "")
                col_idx = col_ref_to_idx(ref) if ref else len(row_dict)
                cell_type = cell.attrib.get("t", "")
                val_el = cell.find("main:v", ns)
                inline_el = cell.find("main:is/main:t", ns)

                val: Any = None
                if cell_type == "s" and val_el is not None and val_el.text is not None:
                    s_idx = int(val_el.text)
                    val = shared_strings[s_idx] if s_idx < len(shared_strings) else ""
                elif cell_type == "inlineStr" and inline_el is not None:
                    val = inline_el.text
                elif val_el is not None and val_el.text is not None:
                    raw = val_el.text
                    if cell_type == "b":
                        val = raw == "1"
                    else:
                        try:
                            num = float(raw)
                            val = int(num) if num.is_integer() else num
                        except ValueError:
                            val = raw
                row_dict[col_idx] = val
                if col_idx + 1 > max_col:
                    max_col = col_idx + 1
            if row_dict:
                rows_data.append(row_dict)

    if len(rows_data) < 2:
        raise ValueError("Excel worksheet does not contain header + data rows.")

    header = [
        str(rows_data[0].get(i, f"Column_{i + 1}") or f"Column_{i + 1}").strip()
        for i in range(max_col)
    ]
    records = [
        [r.get(i, np.nan) for i in range(max_col)]
        for r in rows_data[1:]
    ]
    return pd.DataFrame(records, columns=header)


def load_tabular_file(filename: str, content: bytes) -> pd.DataFrame:
    """Load CSV, TSV, or Excel file bytes into a cleaned Pandas DataFrame."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(content))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(content), encoding="latin-1")
    elif lower.endswith(".tsv"):
        df = pd.read_csv(io.BytesIO(content), sep="\t")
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
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")

    # Normalize column names
    df.columns = [str(c).strip() for c in df.columns]
    # Drop completely empty rows/columns
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        raise ValueError("Uploaded dataset is empty after removing blank rows/columns.")
    return df


def prepare_causal_dataframe(
    df: pd.DataFrame,
    selected_variables: List[str],
    timestamp_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Prepare a clean numeric DataFrame for causal discovery and SCM fitting.

    - Preserves original numeric columns.
    - Encodes low-cardinality categorical/boolean columns to numeric codes while
      recording the exact category mapping for transparency.
    - Imputes missing values with median (numeric) or mode (categorical) and
      reports imputation counts.
    - Drops zero-variance or unusable columns with explicit notes.
    """
    working = df.copy()
    if timestamp_col and timestamp_col in working.columns:
        try:
            parsed_ts = pd.to_datetime(working[timestamp_col], errors="coerce")
            if parsed_ts.notna().mean() > 0.7:
                working = working.assign(_parsed_ts=parsed_ts).sort_values("_parsed_ts").drop(columns=["_parsed_ts"])
        except Exception:
            pass

    clean_cols: Dict[str, pd.Series] = {}
    encoding_map: Dict[str, Dict[str, Any]] = {}
    dropped_columns: List[Dict[str, str]] = []
    imputed_counts: Dict[str, int] = {}

    for col in selected_variables:
        if col not in working.columns or col == timestamp_col:
            continue
        series = working[col]
        missing_ratio = float(series.isna().mean())
        if missing_ratio > 0.5:
            dropped_columns.append(
                {"column": col, "reason": f"Over 50% missing values ({missing_ratio:.0%})."}
            )
            continue

        if pd.api.types.is_bool_dtype(series):
            num_series = series.astype(float)
            encoding_map[col] = {"type": "binary", "mapping": {"False": 0, "True": 1}}
        elif pd.api.types.is_numeric_dtype(series):
            num_series = pd.to_numeric(series, errors="coerce")
        else:
            # Attempt numeric coercion first in case numbers were stored as strings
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
                            "reason": f"High-cardinality non-numeric column ({n_unique} unique values); cannot encode safely for causal modeling.",
                        }
                    )
                    continue
                cat = series.astype("category")
                codes = cat.cat.codes.replace(-1, np.nan).astype(float)
                mapping = {str(label): int(code) for code, label in enumerate(cat.cat.categories)}
                encoding_map[col] = {"type": "categorical_code", "mapping": mapping}
                num_series = codes

        n_missing = int(num_series.isna().sum())
        if n_missing > 0:
            fill_val = float(num_series.median())
            num_series = num_series.fillna(fill_val)
            imputed_counts[col] = n_missing

        if float(num_series.std(ddof=0)) < 1e-10:
            dropped_columns.append(
                {"column": col, "reason": "Zero variance after cleaning."}
            )
            continue

        clean_cols[col] = num_series.reset_index(drop=True)

    clean_df = pd.DataFrame(clean_cols)
    prep_info = {
        "used_columns": list(clean_df.columns),
        "n_rows": int(len(clean_df)),
        "encoding_map": encoding_map,
        "dropped_columns": dropped_columns,
        "imputed_counts": imputed_counts,
    }
    return clean_df, prep_info
