"""Built-in housing demo dataset with explicit injected vs. natural issue tracking."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def generate_housing_demo_dataset(seed: int = 42, n_rows: int = 240) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Generate a realistic tabular Housing Price dataset with deliberate, tracked quality bugs
    so researchers can clearly distinguish intentionally injected defects from natural variance.
    """
    rng = np.random.default_rng(seed)

    neighborhoods = ["Downtown", "Suburban", "Waterfront", "Midtown", "Rural"]
    conditions = ["Good", "Fair", "Excellent", "Needs Work"]

    area_sqft = rng.normal(loc=1850, scale=450, size=n_rows).clip(650, 4200).round(0)
    bedrooms = rng.integers(1, 6, size=n_rows)
    bathrooms = np.clip((bedrooms * 0.75 + rng.normal(0.3, 0.4, n_rows)).round(1), 1.0, 5.0)
    house_age = rng.integers(1, 65, size=n_rows)
    lot_size = rng.normal(loc=5500, scale=1800, size=n_rows).clip(1500, 14000).round(0)
    distance_city_km = rng.uniform(1.0, 35.0, size=n_rows).round(2)
    neighborhood = rng.choice(neighborhoods, size=n_rows, p=[0.24, 0.30, 0.14, 0.22, 0.10])
    condition = rng.choice(conditions, size=n_rows, p=[0.42, 0.25, 0.23, 0.10])

    # Realistic price relationship + natural Gaussian noise
    neigh_bonus = np.array(
        [
            {"Downtown": 75000, "Suburban": 35000, "Waterfront": 140000, "Midtown": 55000, "Rural": -15000}[n]
            for n in neighborhood
        ]
    )
    cond_bonus = np.array(
        [{"Excellent": 45000, "Good": 18000, "Fair": 0, "Needs Work": -28000}[c] for c in condition]
    )

    price = (
        95000
        + area_sqft * 145
        + bedrooms * 18000
        + bathrooms * 12000
        - house_age * 1100
        + lot_size * 4.5
        - distance_city_km * 1800
        + neigh_bonus
        + cond_bonus
        + rng.normal(0, 22000, size=n_rows)
    ).round(2)

    df = pd.DataFrame(
        {
            "area_sqft": area_sqft.astype(float),
            "bedrooms": bedrooms.astype(float),
            "bathrooms": bathrooms.astype(float),
            "house_age": house_age.astype(float),
            "lot_size": lot_size.astype(float),
            "distance_city_km": distance_city_km.astype(float),
            "neighborhood": neighborhood.astype(object),
            "condition": condition.astype(object),
            "hoa_fee_str": [f"${int(v)}" for v in rng.integers(50, 450, size=n_rows)],
            "sale_price": price.astype(float),
        }
    )

    injected_manifest: List[Dict[str, Any]] = []

    # 1. Inject numerical missing values in area_sqft and lot_size
    miss_area_idx = [i for i in [3, 18, 42, 67, 91, 114, 138, 165, 189, 212] if i < n_rows]
    df.loc[miss_area_idx, "area_sqft"] = np.nan
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "missing_numeric",
            "column": "area_sqft",
            "count": len(miss_area_idx),
            "description": f"Injected {len(miss_area_idx)} NaN missing values into numerical feature 'area_sqft'.",
        }
    )

    miss_lot_idx = [i for i in [7, 29, 55, 84, 122, 150, 177, 204] if i < n_rows]
    df.loc[miss_lot_idx, "lot_size"] = np.nan
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "missing_numeric",
            "column": "lot_size",
            "count": len(miss_lot_idx),
            "description": f"Injected {len(miss_lot_idx)} NaN missing values into numerical feature 'lot_size'.",
        }
    )

    # 2. Inject categorical missing values in condition
    miss_cond_idx = [i for i in [12, 48, 76, 105, 143, 198] if i < n_rows]
    df.loc[miss_cond_idx, "condition"] = np.nan
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "missing_categorical",
            "column": "condition",
            "count": len(miss_cond_idx),
            "description": f"Injected {len(miss_cond_idx)} NaN missing values into categorical feature 'condition'.",
        }
    )

    # 3. Inject categorical casing & whitespace inconsistencies in neighborhood & condition
    cat_count = 0
    for idxs, col_name, val in [
        ([5, 19, 33], "neighborhood", "downtown"),
        ([44, 61], "neighborhood", " SUBURBAN "),
        ([88, 102], "neighborhood", "WaterFront"),
        ([11, 25], "condition", "good "),
        ([71, 95], "condition", "EXCELLENT"),
    ]:
        valid_idxs = [i for i in idxs if i < n_rows]
        if valid_idxs:
            df.loc[valid_idxs, col_name] = val
            cat_count += len(valid_idxs)
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "categorical_inconsistency",
            "column": "neighborhood, condition",
            "count": cat_count,
            "description": "Injected mixed-case and whitespace-padded labels ('downtown', ' SUBURBAN ', 'WaterFront', 'good ', 'EXCELLENT').",
        }
    )

    # 4. Inject extreme numerical outliers in area_sqft and house_age / invalid negative house_age
    out_area = [i for i in [14, 130] if i < n_rows]
    if out_area:
        df.loc[out_area, "area_sqft"] = [28500.0, 34000.0][: len(out_area)]
    out_price = [i for i in [22, 160] if i < n_rows]
    if out_price:
        df.loc[out_price, "sale_price"] = [4200000.0, 5100000.0][: len(out_price)]
    inv_age = [i for i in [37, 172] if i < n_rows]
    if inv_age:
        df.loc[inv_age, "house_age"] = [-12.0, -5.0][: len(inv_age)]
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "outliers",
            "column": "area_sqft, sale_price",
            "count": len(out_area) + len(out_price),
            "description": "Injected extreme high-magnitude outliers in area_sqft and sale_price.",
        }
    )
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "invalid_values",
            "column": "house_age",
            "count": len(inv_age),
            "description": "Injected impossible negative values (-12, -5) in 'house_age'.",
        }
    )

    # 5. Inject numeric-as-string formatting (hoa_fee_str already has '$' prefix, plus add comma formatting)
    fmt_idx = [i for i in [0, 9, 27] if i < n_rows]
    if fmt_idx:
        df.loc[fmt_idx, "hoa_fee_str"] = ["$1,200", " 350 ", "$295"][: len(fmt_idx)]
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "incorrect_dtype",
            "column": "hoa_fee_str",
            "count": n_rows,
            "description": "Stored numeric HOA fees as currency strings ('$1,200', ' 350 ') requiring safe numeric parsing.",
        }
    )

    # 6. Inject exact duplicate rows
    dup_indices = [i for i in [1, 2, 15, 28, 50, 63, 77, 99] if i < n_rows]
    dup_rows = df.iloc[dup_indices].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)
    injected_manifest.append(
        {
            "origin": "intentionally_injected",
            "category": "duplicates",
            "column": "ALL_COLUMNS",
            "count": len(dup_rows),
            "description": "Appended 8 exact duplicate rows to simulate ingestion replay.",
        }
    )

    return df, injected_manifest
