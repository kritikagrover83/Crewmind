"""Tests for Detection, RAG, Diagnosis, LangGraph execution, and Original Data Preservation."""

import uuid
from pathlib import Path
import pandas as pd

from app import config, db
from app.graph.state import AGENT_ORDER
from app.graph.workflow import run_workflow_pipeline
from app.services.demo_data import generate_housing_demo_dataset
from app.services.profiling import profile_dataframe


def _setup_temp_env(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "REPAIRED_DIR", tmp_path / "repaired")
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "crewmind_test.db")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "crewmind_test.db")
    import app.graph.agents as agents_mod

    monkeypatch.setattr(agents_mod, "REPAIRED_DIR", tmp_path / "repaired")
    monkeypatch.setattr(agents_mod, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    config.ensure_directories()
    db.init_db()


def test_full_langgraph_pipeline_on_demo_dataset(tmp_path: Path, monkeypatch):
    _setup_temp_env(tmp_path, monkeypatch)
    df, manifest = generate_housing_demo_dataset(seed=42, n_rows=200)
    raw_path = tmp_path / "uploads" / "demo.csv"
    df.to_csv(raw_path, index=False)
    raw_bytes_before = raw_path.read_bytes()

    ds_id = "ds_test_demo"
    prof = profile_dataframe(df, target_column="sale_price")
    db.save_dataset(ds_id, "demo.csv", str(raw_path), True, prof["rows"], prof["columns"], prof, manifest)

    wf_id = f"wf_{uuid.uuid4().hex[:8]}"
    init_statuses = {a: "pending" for a in AGENT_ORDER}
    init_state = {
        "workflow_id": wf_id,
        "dataset_id": ds_id,
        "dataset_name": "demo.csv",
        "raw_file_path": str(raw_path),
        "target_column": "sale_price",
        "task_type": "regression",
        "require_approval": False,
        "approval_granted": False,
        "max_retries": 2,
        "retry_count": 0,
        "force_recovery_test": False,
        "resume_from_repair": False,
        "agent_statuses": init_statuses,
    }
    db.create_workflow(wf_id, ds_id, "demo.csv", "sale_price", "regression", False, 2, init_statuses, init_state)

    final_state = run_workflow_pipeline(wf_id, init_state)

    # Original data preserved byte-for-byte
    assert raw_path.read_bytes() == raw_bytes_before

    # Issues detected & diagnosed
    categories = {i["category"] for i in final_state["detected_issues"]}
    assert "duplicates" in categories
    assert "missing_numeric" in categories
    assert "missing_categorical" in categories
    assert "incorrect_dtype" in categories
    assert "categorical_inconsistency" in categories
    assert "invalid_values" in categories
    assert "outliers" in categories

    assert len(final_state["diagnosis"]) == len(final_state["detected_issues"])
    assert len(final_state["rag_matches"]) == len(final_state["detected_issues"])

    # Repairs verified
    rep_df = pd.read_csv(final_state["repaired_file_path"])
    assert rep_df.duplicated().sum() == 0
    assert rep_df["area_sqft"].isna().sum() == 0
    assert rep_df["condition"].isna().sum() == 0
    assert (rep_df["house_age"] < 0).sum() == 0
    assert pd.api.types.is_numeric_dtype(rep_df["hoa_fee_str"])

    assert final_state["validation"]["passed"] is True
    assert final_state["quality_after"] > final_state["quality_before"]
    assert final_state["model_evaluation"]["evaluatable"] is True
    assert "r2" in final_state["model_evaluation"]["after"]["metrics"]
    assert final_state["final_report"]["workflow_id"] == wf_id
    assert len(final_state["recommendations"]) >= 1
    assert len(db.get_agent_logs(wf_id)) >= 10
