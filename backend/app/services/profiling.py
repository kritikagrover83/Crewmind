"""Dataset loading (CSV/Excel), profiling, column & target inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


COMMON_TARGET_NAMES = {
    "target",
    "label",
    "y",
    "price",
    "sale_price",
    "class",
    "outcome",
    "churn",
    "survived",
    "medv",
    "quality",
    "diagnosis",
    "status",
}


def load_dataframe(file_path: Path) -> pd.DataFrame:
    """Safely load a CSV or Excel file into a Pandas DataFrame."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(file_path)
        except UnicodeDecodeError:
            return pd.read_csv(file_path, encoding="latin-1")
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported file format '{suffix}'. Supported formats: .csv, .xlsx, .xls")


def infer_target_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically identify the most likely target column."""
    if df.empty or len(df.columns) == 0:
        return None
    for col in df.columns:
        if str(col).strip().lower() in COMMON_TARGET_NAMES:
            return str(col)
    # Fallback: last column if dataset has >= 2 columns
    return str(df.columns[-1])


def infer_task_type(df: pd.DataFrame, target_column: Optional[str]) -> str:
    """Infer whether the supervised task is regression or classification."""
    if not target_column or target_column not in df.columns:
        return "unsupervised"
    series = df[target_column].dropna()
    if series.empty:
        return "unsupervised"
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return "classification"
    if pd.api.types.is_numeric_dtype(series):
        nunique = series.nunique()
        is_whole = bool((series.dropna() % 1 == 0).all())
        if nunique <= 2:
            return "classification"
        if nunique <= 15 and (pd.api.types.is_integer_dtype(series) or is_whole) and len(series) > nunique * 2:
            return "classification"
        return "regression"
    return "classification"


def compute_quality_score(df: pd.DataFrame) -> Tuple[float, Dict[str, Any]]:
    """
    Compute a deterministic, transparent Data Quality Score (0-100) from completeness,
    uniqueness, numeric-outlier cleanliness, and categorical/type consistency.
    """
    if df.empty:
        return 0.0, {"completeness": 0.0, "uniqueness": 0.0, "type_validity": 0.0, "outlier_cleanliness": 0.0}

    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    null_cells = int(df.isna().sum().sum())
    completeness = max(0.0, 1.0 - (null_cells / total_cells))

    dup_rows = int(df.duplicated().sum())
    uniqueness = max(0.0, 1.0 - (dup_rows / max(len(df), 1)))

    # Type validity: penalize object columns that look >=80% parseable as numeric
    suspicious_type_cols = 0
    for col in df.select_dtypes(include=["object", "string"]).columns:
        s = df[col].dropna().astype(str).str.strip()
        if len(s) == 0:
            continue
        cleaned = s.str.replace(r"[\$,%\s]", "", regex=True)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            suspicious_type_cols += 1
    type_validity = max(0.0, 1.0 - (suspicious_type_cols / max(len(df.columns), 1)))

    # Outlier cleanliness across numeric columns using IQR
    outlier_cells = 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    num_total = max(int(len(df) * max(len(numeric_cols), 1)), 1)
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 8:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_cells += int(((s < low) | (s > high)).sum())
    outlier_cleanliness = max(0.0, 1.0 - min(1.0, (outlier_cells / num_total) * 4.0))

    score = round(
        (0.35 * completeness + 0.25 * uniqueness + 0.20 * type_validity + 0.20 * outlier_cleanliness) * 100.0,
        2,
    )
    breakdown = {
        "completeness": round(completeness * 100.0, 2),
        "uniqueness": round(uniqueness * 100.0, 2),
        "type_validity": round(type_validity * 100.0, 2),
        "outlier_cleanliness": round(outlier_cleanliness * 100.0, 2),
        "missing_cells": null_cells,
        "duplicate_rows": dup_rows,
        "outlier_cells": outlier_cells,
        "suspicious_type_columns": suspicious_type_cols,
    }
    return score, breakdown


def profile_dataframe(df: pd.DataFrame, target_column: Optional[str] = None) -> Dict[str, Any]:
    """Generate comprehensive profiling metadata and a JSON-safe preview."""
    suggested_target = target_column if (target_column and target_column in df.columns) else infer_target_column(df)
    task_type = infer_task_type(df, suggested_target)
    quality_score, quality_breakdown = compute_quality_score(df)

    columns_info: List[Dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        col_info: Dict[str, Any] = {
            "name": str(col),
            "dtype": str(s.dtype),
            "missing_count": missing_count,
            "missing_pct": round((missing_count / max(len(df), 1)) * 100.0, 2),
            "unique_count": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            col_info["stats"] = {
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std": round(float(s.std()) if len(s.dropna()) > 1 else 0.0, 4),
            }
        else:
            top_vals = s.dropna().astype(str).value_counts().head(5).to_dict()
            col_info["top_values"] = {str(k): int(v) for k, v in top_vals.items()}
        columns_info.append(col_info)

    # JSON-safe preview (first 15 rows, NaN -> None)
    preview_df = df.head(15).copy()
    preview = preview_df.where(pd.notna(preview_df), None).to_dict(orient="records")
    # Convert numpy scalars to native python types
    clean_preview: List[Dict[str, Any]] = []
    for row in preview:
        clean_row = {}
        for k, v in row.items():
            if isinstance(v, (np.integer,)):
                clean_row[str(k)] = int(v)
            elif isinstance(v, (np.floating,)):
                clean_row[str(k)] = None if np.isnan(v) else float(v)
            elif isinstance(v, (np.bool_,)):
                clean_row[str(k)] = bool(v)
            else:
                clean_row[str(k)] = v
        clean_preview.append(clean_row)

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "suggested_target": suggested_target,
        "task_type": task_type,
        "quality_score": quality_score,
        "quality_breakdown": quality_breakdown,
        "columns_info": columns_info,
        "preview": clean_preview,
    }
