"""Scikit-learn model evaluation before and after repair using consistent, leakage-free splits."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _evaluate_single_dataset(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and evaluate a scikit-learn model on a single dataset with leakage-free preprocessing."""
    if target_column not in df.columns:
        return {"evaluatable": False, "reason": f"Target column '{target_column}' not found in dataset."}

    work_df = df.dropna(subset=[target_column]).copy()
    if len(work_df) < 25:
        return {
            "evaluatable": False,
            "reason": f"Insufficient labeled rows ({len(work_df)} < 25 required for reliable train/test evaluation).",
        }

    X = work_df.drop(columns=[target_column])
    y = work_df[target_column]

    if X.shape[1] == 0:
        return {"evaluatable": False, "reason": "No feature columns remain after excluding target."}

    if task_type == "classification" and y.nunique() < 2:
        return {"evaluatable": False, "reason": "Classification target has fewer than 2 distinct classes."}

    stratify = None
    if task_type == "classification":
        min_class_count = int(y.value_counts().min())
        if min_class_count >= 2:
            stratify = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=seed, stratify=stratify
        )
    except Exception as exc:
        return {"evaluatable": False, "reason": f"Train/test split failed: {exc}"}

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    # Coerce categorical columns to string safely so mixed types don't break OneHotEncoder
    for c in categorical_cols:
        X_train[c] = X_train[c].astype(str)
        X_test[c] = X_test[c].astype(str)

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
                    ]
                ),
                categorical_cols,
            )
        )

    if not transformers:
        return {"evaluatable": False, "reason": "No valid numeric or categorical features available."}

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if task_type == "regression":
        y_train_num = pd.to_numeric(y_train, errors="coerce")
        y_test_num = pd.to_numeric(y_test, errors="coerce")
        valid_train = y_train_num.notna()
        valid_test = y_test_num.notna()
        if valid_train.sum() < 15 or valid_test.sum() < 5:
            return {"evaluatable": False, "reason": "Insufficient numeric target values for regression evaluation."}
        X_train, y_train = X_train.loc[valid_train], y_train_num.loc[valid_train]
        X_test, y_test = X_test.loc[valid_test], y_test_num.loc[valid_test]

        model = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("est", RandomForestRegressor(n_estimators=80, random_state=seed, n_jobs=1)),
            ]
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        return {
            "evaluatable": True,
            "task_type": "regression",
            "model_name": "RandomForestRegressor",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "metrics": {
                "r2": round(float(r2_score(y_test, preds)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "rmse": round(rmse, 4),
            },
        }
    else:
        y_train_str = y_train.astype(str)
        y_test_str = y_test.astype(str)
        model = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("est", RandomForestClassifier(n_estimators=80, random_state=seed, n_jobs=1)),
            ]
        )
        model.fit(X_train, y_train_str)
        preds = model.predict(X_test)
        return {
            "evaluatable": True,
            "task_type": "classification",
            "model_name": "RandomForestClassifier",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "metrics": {
                "accuracy": round(float(accuracy_score(y_test_str, preds)), 4),
                "precision": round(float(precision_score(y_test_str, preds, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test_str, preds, average="weighted", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test_str, preds, average="weighted", zero_division=0)), 4),
            },
        }


def evaluate_before_and_after(
    raw_df: pd.DataFrame,
    repaired_df: pd.DataFrame,
    target_column: Optional[str],
    task_type: str,
) -> Dict[str, Any]:
    """Compare downstream Scikit-learn performance on raw vs repaired datasets."""
    if not target_column or task_type not in ("regression", "classification"):
        return {
            "evaluatable": False,
            "reason": f"ML evaluation skipped: task type is '{task_type}' or no target column selected.",
            "before": None,
            "after": None,
            "deltas": {},
        }

    before_res = _evaluate_single_dataset(raw_df, target_column, task_type, seed=42)
    after_res = _evaluate_single_dataset(repaired_df, target_column, task_type, seed=42)

    if not before_res.get("evaluatable") or not after_res.get("evaluatable"):
        return {
            "evaluatable": False,
            "reason": before_res.get("reason") or after_res.get("reason") or "Evaluation could not be completed.",
            "before": before_res,
            "after": after_res,
            "deltas": {},
        }

    deltas: Dict[str, float] = {}
    for metric, after_val in after_res["metrics"].items():
        before_val = before_res["metrics"].get(metric)
        if before_val is not None:
            deltas[metric] = round(after_val - before_val, 4)

    return {
        "evaluatable": True,
        "task_type": task_type,
        "target_column": target_column,
        "before": before_res,
        "after": after_res,
        "deltas": deltas,
    }
