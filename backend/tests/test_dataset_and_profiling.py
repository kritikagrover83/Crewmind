"""Tests for dataset loading, demo dataset generation, and profiling."""

from pathlib import Path
import pandas as pd

from app.services.demo_data import generate_housing_demo_dataset
from app.services.profiling import compute_quality_score, infer_target_column, infer_task_type, load_dataframe, profile_dataframe


def test_demo_dataset_generation_and_manifest():
    df, manifest = generate_housing_demo_dataset(seed=42, n_rows=240)
    assert len(df) == 248  # 240 + 8 injected duplicates
    assert df.duplicated().sum() == 8
    assert df["area_sqft"].isna().sum() == 10
    assert df["condition"].isna().sum() == 6
    assert any(m["category"] == "outliers" and m["origin"] == "intentionally_injected" for m in manifest)


def test_profiling_and_csv_excel_roundtrip(tmp_path: Path):
    df = pd.DataFrame(
        {
            "feature_a": [1.0, 2.0, None, 4.0, 5.0],
            "category_b": ["A", "B", "A", "B", "A"],
            "target": [10.5, 20.1, 30.2, 40.3, 50.4],
        }
    )
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)
    loaded_csv = load_dataframe(csv_path)
    assert loaded_csv.shape == (5, 3)

    xlsx_path = tmp_path / "sample.xlsx"
    df.to_excel(xlsx_path, index=False)
    loaded_xlsx = load_dataframe(xlsx_path)
    assert loaded_xlsx.shape == (5, 3)

    assert infer_target_column(loaded_csv) == "target"
    assert infer_task_type(loaded_csv, "target") == "regression"

    prof = profile_dataframe(loaded_csv)
    assert prof["rows"] == 5
    assert prof["columns"] == 3
    score, breakdown = compute_quality_score(loaded_csv)
    assert 0.0 <= score <= 100.0
    assert breakdown["missing_cells"] == 1
