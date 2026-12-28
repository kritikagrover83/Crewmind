"""Comprehensive ML dataset issue detection combining Pandas, NumPy, SciPy, and Deepchecks."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


NON_NEGATIVE_COL_HINTS = (
    "age",
    "price",
    "cost",
    "fee",
    "area",
    "sqft",
    "lot",
    "size",
    "count",
    "num",
    "bed",
    "bath",
    "room",
    "distance",
    "km",
    "miles",
    "income",
    "salary",
    "quantity",
    "qty",
    "duration",
    "weight",
    "height",
)

SENTINEL_STRINGS = {"na", "n/a", "null", "none", "nan", "?", "-", "--", "missing", "unknown"}


def _issue_id(category: str, column: str) -> str:
    digest = hashlib.md5(f"{category}:{column}".encode("utf-8")).hexdigest()[:8]
    return f"{category}_{digest}"


def _run_deepchecks_checks(
    df: pd.DataFrame, target_column: Optional[str], task_type: str
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute real Deepchecks tabular checks safely and return structured findings + execution metadata.
    """
    findings: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"deepchecks_available": False, "checks_executed": [], "checks_skipped": []}

    try:
        from deepchecks.tabular import Dataset as DcDataset
        from deepchecks.tabular.checks import (
            DataDuplicates,
            MixedDataTypes,
            MixedNulls,
            OutlierSampleDetection,
            TrainTestFeatureDrift,
        )

        meta["deepchecks_available"] = True
    except Exception as exc:
        meta["error"] = f"Deepchecks import unavailable: {exc}"
        return findings, meta

    label = target_column if (target_column and target_column in df.columns and df[target_column].notna().sum() >= 5) else None
    cat_features = [
        c for c in df.select_dtypes(include=["object", "string", "category", "bool"]).columns if c != label
    ]

    try:
        # Deepchecks requires dropna on label if label is set, or pass None for dataset-wide checks
        dc_df = df.copy()
        if label and dc_df[label].isna().any():
            dc_df = dc_df.dropna(subset=[label])
        ds = DcDataset(
            dc_df,
            label=label,
            cat_features=[c for c in cat_features if c in dc_df.columns],
            label_type="regression" if task_type == "regression" else ("classification_binary" if label and dc_df[label].nunique() == 2 else None),
        )
    except Exception as exc:
        meta["checks_skipped"].append({"check": "DatasetInit", "reason": str(exc)})
        return findings, meta

    # 1. DataDuplicates
    try:
        res = DataDuplicates().run(ds)
        meta["checks_executed"].append("DataDuplicates")
        dup_val = res.value if isinstance(res.value, (int, float)) else 0
        if dup_val and float(dup_val) > 0:
            findings.append({"check": "DataDuplicates", "ratio": float(dup_val)})
    except Exception as exc:
        meta["checks_skipped"].append({"check": "DataDuplicates", "reason": str(exc)})

    # 2. MixedDataTypes
    try:
        res = MixedDataTypes().run(ds)
        meta["checks_executed"].append("MixedDataTypes")
        if isinstance(res.value, dict):
            for col, info in res.value.items():
                if isinstance(info, dict) and info.get("strings", 0) > 0 and info.get("numbers", 0) > 0:
                    findings.append({"check": "MixedDataTypes", "column": str(col), "info": info})
    except Exception as exc:
        meta["checks_skipped"].append({"check": "MixedDataTypes", "reason": str(exc)})

    # 3. MixedNulls
    try:
        res = MixedNulls().run(ds)
        meta["checks_executed"].append("MixedNulls")
        if isinstance(res.value, dict):
            for col, vals in res.value.items():
                if vals:
                    findings.append({"check": "MixedNulls", "column": str(col), "details": str(vals)[:200]})
    except Exception as exc:
        meta["checks_skipped"].append({"check": "MixedNulls", "reason": str(exc)})

    # 4. OutlierSampleDetection (only on numeric subset if >= 20 rows and >= 2 numeric cols)
    try:
        num_cols = [c for c in dc_df.select_dtypes(include=[np.number]).columns if c != label]
        if len(dc_df) >= 20 and len(num_cols) >= 2:
            num_df = dc_df[num_cols].dropna()
            if len(num_df) >= 20:
                num_ds = DcDataset(num_df, cat_features=[])
                res = OutlierSampleDetection(n_samples=len(num_df)).run(num_ds)
                meta["checks_executed"].append("OutlierSampleDetection")
                if hasattr(res, "value") and isinstance(res.value, dict):
                    n_out = res.value.get("n_outliers", 0)
                    if n_out:
                        findings.append({"check": "OutlierSampleDetection", "n_outliers": int(n_out)})
    except Exception as exc:
        meta["checks_skipped"].append({"check": "OutlierSampleDetection", "reason": str(exc)})

    # 5. TrainTestFeatureDrift (80/20 split check to surface train/test inconsistencies)
    try:
        if len(dc_df) >= 30:
            split_idx = int(len(dc_df) * 0.8)
            train_df = dc_df.iloc[:split_idx].copy()
            test_df = dc_df.iloc[split_idx:].copy()
            train_ds = DcDataset(train_df, label=label, cat_features=[c for c in cat_features if c in train_df.columns])
            test_ds = DcDataset(test_df, label=label, cat_features=[c for c in cat_features if c in test_df.columns])
            res = TrainTestFeatureDrift().run(train_ds, test_ds)
            meta["checks_executed"].append("TrainTestFeatureDrift")
            if isinstance(res.value, dict):
                drifted = {k: v for k, v in res.value.items() if isinstance(v, dict) and v.get("Drift score", 0) > 0.2}
                if drifted:
                    findings.append({"check": "TrainTestFeatureDrift", "drifted_columns": list(drifted.keys())})
    except Exception as exc:
        meta["checks_skipped"].append({"check": "TrainTestFeatureDrift", "reason": str(exc)})

    return findings, meta


def detect_issues(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    task_type: str = "regression",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Detect ML workflow data quality issues using Pandas, NumPy, SciPy, and Deepchecks.
    Returns (issues_list, detection_metadata).
    """
    issues: List[Dict[str, Any]] = []
    dc_findings, dc_meta = _run_deepchecks_checks(df, target_column, task_type)
    dc_checks_map = {f.get("check"): f for f in dc_findings}

    n_rows = max(len(df), 1)

    # 1. Duplicate rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        severity = "high" if (dup_count / n_rows) >= 0.03 else "medium"
        issues.append(
            {
                "issue_id": _issue_id("duplicates", "ALL_COLUMNS"),
                "issue_name": "Duplicate Records Detected",
                "category": "duplicates",
                "affected_column": "ALL_COLUMNS",
                "affected_records": dup_count,
                "severity": severity,
                "explanation": (
                    f"Found {dup_count} exact duplicate rows ({round(dup_count / n_rows * 100, 2)}% of dataset). "
                    "Duplicates distort sample weights and risk train/test data leakage."
                ),
                "evidence": {
                    "duplicate_row_count": dup_count,
                    "sample_indices": df.index[df.duplicated()].tolist()[:10],
                    "deepchecks_verified": "DataDuplicates" in dc_meta.get("checks_executed", []),
                },
            }
        )

    # 2. Missing values (including sentinel strings) & Incorrect data types
    for col in df.columns:
        s = df[col]
        is_target = col == target_column
        null_mask = s.isna()
        sentinel_count = 0
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            lowered = s.dropna().astype(str).str.strip().str.lower()
            sentinel_count = int(lowered.isin(SENTINEL_STRINGS).sum())
        total_missing = int(null_mask.sum()) + sentinel_count

        if total_missing > 0:
            if is_target:
                category = "missing_target"
                severity = "critical"
                issue_name = f"Missing Values in Target Column '{col}'"
            elif pd.api.types.is_numeric_dtype(s):
                category = "missing_numeric"
                severity = "high" if (total_missing / n_rows) >= 0.05 else "medium"
                issue_name = f"Missing Numerical Values in '{col}'"
            else:
                category = "missing_categorical"
                severity = "high" if (total_missing / n_rows) >= 0.05 else "medium"
                issue_name = f"Missing Categorical Values in '{col}'"

            issues.append(
                {
                    "issue_id": _issue_id(category, str(col)),
                    "issue_name": issue_name,
                    "category": category,
                    "affected_column": str(col),
                    "affected_records": total_missing,
                    "severity": severity,
                    "explanation": (
                        f"Column '{col}' has {total_missing} missing/sentinel values "
                        f"({round(total_missing / n_rows * 100, 2)}% of rows)."
                    ),
                    "evidence": {
                        "nan_count": int(null_mask.sum()),
                        "sentinel_count": sentinel_count,
                        "missing_pct": round(total_missing / n_rows * 100, 2),
                        "dtype": str(s.dtype),
                    },
                }
            )

        # Incorrect data type: numeric stored as string/object (e.g. "$450", "1,200")
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            non_null = s.dropna().astype(str).str.strip()
            if len(non_null) >= 5:
                cleaned = non_null.str.replace(r"[\$,%\s]", "", regex=True)
                parsed = pd.to_numeric(cleaned, errors="coerce")
                parse_rate = float(parsed.notna().mean())
                has_formatting = bool(non_null.str.contains(r"[\$,%\s]", regex=True).any())
                if parse_rate >= 0.80 and (has_formatting or not pd.api.types.is_numeric_dtype(s)):
                    issues.append(
                        {
                            "issue_id": _issue_id("incorrect_dtype", str(col)),
                            "issue_name": f"Numeric Values Stored as String in '{col}'",
                            "category": "incorrect_dtype",
                            "affected_column": str(col),
                            "affected_records": int(parsed.notna().sum()),
                            "severity": "high",
                            "explanation": (
                                f"Column '{col}' has dtype '{s.dtype}', yet {round(parse_rate * 100, 1)}% of non-null "
                                "values parse as numeric once currency/comma/whitespace formatting is stripped."
                            ),
                            "evidence": {
                                "current_dtype": str(s.dtype),
                                "numeric_parse_rate": round(parse_rate, 4),
                                "sample_raw_values": non_null.head(5).tolist(),
                            },
                        }
                    )

    # 3. Invalid domain values (negatives in non-negative columns, +/-inf)
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col]
        inf_count = int(np.isinf(s.dropna()).sum())
        col_lower = str(col).lower()
        neg_count = 0
        if any(hint in col_lower for hint in NON_NEGATIVE_COL_HINTS):
            neg_count = int((s.dropna() < 0).sum())
        invalid_count = inf_count + neg_count
        if invalid_count > 0:
            issues.append(
                {
                    "issue_id": _issue_id("invalid_values", str(col)),
                    "issue_name": f"Invalid Domain Values in '{col}'",
                    "category": "invalid_values",
                    "affected_column": str(col),
                    "affected_records": invalid_count,
                    "severity": "high",
                    "explanation": (
                        f"Column '{col}' contains {neg_count} negative values in a non-negative domain "
                        f"and {inf_count} infinite values."
                    ),
                    "evidence": {
                        "negative_count": neg_count,
                        "infinite_count": inf_count,
                        "sample_invalid": s[(s < 0) | np.isinf(s)].head(5).tolist(),
                    },
                }
            )

    # 4. Numerical outliers (IQR + MAD check)
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 10 or s.nunique() < 5:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        # Focus on severe/notable outliers beyond 2.2*IQR or extreme Z-score so normal tails don't flood false positives
        extreme_low, extreme_high = q1 - 2.2 * iqr, q3 + 2.2 * iqr
        outlier_mask = (s < extreme_low) | (s > extreme_high)
        outlier_count = int(outlier_mask.sum())
        if outlier_count > 0:
            severity = "high" if col == target_column or outlier_count >= 5 else "medium"
            issues.append(
                {
                    "issue_id": _issue_id("outliers", str(col)),
                    "issue_name": f"Numerical Outliers in '{col}'",
                    "category": "outliers",
                    "affected_column": str(col),
                    "affected_records": outlier_count,
                    "severity": severity,
                    "explanation": (
                        f"Detected {outlier_count} extreme numerical outliers in '{col}' outside "
                        f"[{round(extreme_low, 2)}, {round(extreme_high, 2)}] (standard IQR bounds [{round(low, 2)}, {round(high, 2)}])."
                    ),
                    "evidence": {
                        "q1": round(q1, 4),
                        "q3": round(q3, 4),
                        "iqr": round(iqr, 4),
                        "iqr_bounds": [round(low, 4), round(high, 4)],
                        "sample_outliers": [round(float(v), 4) for v in s[outlier_mask].head(5).tolist()],
                        "deepchecks_outlier_meta": dc_checks_map.get("OutlierSampleDetection"),
                    },
                }
            )

    # 5. Categorical inconsistencies (leading/trailing whitespace or casing fragmentation)
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        if col == target_column:
            # Still check target categorical inconsistencies if classification
            pass
        s = df[col].dropna().astype(str)
        if len(s) == 0:
            continue
        # Skip columns already flagged as numeric-as-string
        if any(i["category"] == "incorrect_dtype" and i["affected_column"] == str(col) for i in issues):
            continue
        if s.nunique() > max(50, int(0.4 * len(s))):
            continue  # Likely free-text or IDs

        normalized = s.str.strip().str.lower()
        raw_unique = s.nunique()
        norm_unique = normalized.nunique()
        whitespace_or_case_diff = s[s != s.str.strip().str.title()]
        if raw_unique > norm_unique:
            # Find which canonical groups have >1 surface variant
            variants: Dict[str, List[str]] = {}
            for val in s.unique():
                key = val.strip().lower()
                variants.setdefault(key, []).append(val)
            inconsistent_groups = {k: v for k, v in variants.items() if len(v) > 1}
            affected = int(s[normalized.isin(inconsistent_groups.keys()) & (~s.isin([v[0] for v in inconsistent_groups.values()]))].shape[0])
            # Count all non-majority variants in inconsistent groups
            non_majority_count = 0
            for key, var_list in inconsistent_groups.items():
                counts = s[normalized == key].value_counts()
                if len(counts) > 1:
                    non_majority_count += int(counts.iloc[1:].sum())

            issues.append(
                {
                    "issue_id": _issue_id("categorical_inconsistency", str(col)),
                    "issue_name": f"Categorical Casing / Whitespace Inconsistency in '{col}'",
                    "category": "categorical_inconsistency",
                    "affected_column": str(col),
                    "affected_records": max(non_majority_count, 1),
                    "severity": "medium",
                    "explanation": (
                        f"Column '{col}' has {raw_unique} distinct raw categories that collapse into {norm_unique} "
                        f"canonical labels after stripping whitespace and normalizing case."
                    ),
                    "evidence": {
                        "raw_unique": int(raw_unique),
                        "canonical_unique": int(norm_unique),
                        "variant_groups": inconsistent_groups,
                    },
                }
            )

    # 6. Potential Data Leakage (near-perfect target correlation or unique ID predictor)
    if target_column and target_column in df.columns and pd.api.types.is_numeric_dtype(df[target_column]):
        target_s = df[target_column]
        for col in df.select_dtypes(include=[np.number]).columns:
            if col == target_column:
                continue
            valid = df[[col, target_column]].dropna()
            if len(valid) >= 15 and valid[col].nunique() > 1 and valid[target_column].nunique() > 1:
                corr = abs(float(valid[col].corr(valid[target_column])))
                if not np.isnan(corr) and corr >= 0.96:
                    issues.append(
                        {
                            "issue_id": _issue_id("data_leakage", str(col)),
                            "issue_name": f"Potential Target Leakage in '{col}'",
                            "category": "data_leakage",
                            "affected_column": str(col),
                            "affected_records": len(valid),
                            "severity": "critical",
                            "explanation": (
                                f"Feature '{col}' has |correlation| = {round(corr, 4)} with target '{target_column}', "
                                "indicating possible post-outcome leakage or proxy target inclusion."
                            ),
                            "evidence": {"abs_pearson_correlation": round(corr, 4)},
                        }
                    )

    # Check ID-like columns (100% unique string/int column with 'id' in name)
    for col in df.columns:
        if col == target_column:
            continue
        if "id" in str(col).lower().split("_") or str(col).lower().endswith("id"):
            if df[col].nunique(dropna=True) >= 0.95 * len(df) and len(df) >= 20:
                issues.append(
                    {
                        "issue_id": _issue_id("data_leakage", str(col)),
                        "issue_name": f"High-Cardinality Identifier Column '{col}'",
                        "category": "data_leakage",
                        "affected_column": str(col),
                        "affected_records": len(df),
                        "severity": "low",
                        "explanation": (
                            f"Column '{col}' appears to be an identifier ({df[col].nunique()} unique values across "
                            f"{len(df)} rows). Including IDs in ML models risks spurious memorization."
                        ),
                        "evidence": {"unique_ratio": round(df[col].nunique() / n_rows, 4)},
                    }
                )

    # 7. Distribution shift / Train-Test Split Inconsistency (first 80% vs last 20% KS test)
    if len(df) >= 40:
        split_idx = int(len(df) * 0.8)
        drifted_cols: List[Dict[str, Any]] = []
        for col in df.select_dtypes(include=[np.number]).columns:
            a = df[col].iloc[:split_idx].dropna()
            b = df[col].iloc[split_idx:].dropna()
            if len(a) >= 15 and len(b) >= 10 and a.nunique() > 3:
                stat, pval = stats.ks_2samp(a, b)
                if pval < 0.01 and stat > 0.25:
                    drifted_cols.append({"column": str(col), "ks_stat": round(float(stat), 4), "p_value": round(float(pval), 5)})
        if drifted_cols:
            issues.append(
                {
                    "issue_id": _issue_id("distribution_shift", ",".join(d["column"] for d in drifted_cols)),
                    "issue_name": "Train/Test Slice Distribution Shift Detected",
                    "category": "distribution_shift",
                    "affected_column": ", ".join(d["column"] for d in drifted_cols),
                    "affected_records": len(df) - split_idx,
                    "severity": "medium",
                    "explanation": (
                        "Two-sample Kolmogorov-Smirnov test detected statistically significant distribution shift "
                        "between the initial 80% and trailing 20% partitions."
                    ),
                    "evidence": {"drifted_columns": drifted_cols, "deepchecks_drift": dc_checks_map.get("TrainTestFeatureDrift")},
                }
            )

    severity_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    issues.sort(key=lambda x: (severity_rank.get(x["severity"], 4), -x["affected_records"]))

    return issues, dc_meta
