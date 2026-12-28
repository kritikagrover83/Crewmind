"""Tests for Recovery loop, Human Approval pause/resume, and Rollback."""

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
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "crewmind_rec_test.db")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "crewmind_rec_test.db")
    import app.graph.agents as agents_mod

    monkeypatch.setattr(agents_mod, "REPAIRED_DIR", tmp_path / "repaired")
    monkeypatch.setattr(agents_mod, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    config.ensure_directories()
    db.init_db()


def test_recovery_agent_loop_on_validation_failure(tmp_path: Path, monkeypatch):
    _setup_temp_env(tmp_path, monkeypatch)
    df, manifest = generate_housing_demo_dataset(seed=7, n_rows=140)
    raw_path = tmp_path / "uploads" / "rec_demo.csv"
    df.to_csv(raw_path, index=False)

    prof = profile_dataframe(df, target_column="sale_price")
    db.save_dataset("ds_rec", "rec_demo.csv", str(raw_path), True, prof["rows"], prof["columns"], prof, manifest)

    wf_id = f"wf_{uuid.uuid4().hex[:8]}"
    init_statuses = {a: "pending" for a in AGENT_ORDER}
    init_state = {
        "workflow_id": wf_id,
        "dataset_id": "ds_rec",
        "dataset_name": "rec_demo.csv",
        "raw_file_path": str(raw_path),
        "target_column": "sale_price",
        "task_type": "regression",
        "require_approval": False,
        "approval_granted": False,
        "max_retries": 2,
        "retry_count": 0,
        "force_recovery_test": True,
        "resume_from_repair": False,
        "agent_statuses": init_statuses,
    }
    db.create_workflow(wf_id, "ds_rec", "rec_demo.csv", "sale_price", "regression", False, 2, init_statuses, init_state)

    final_state = run_workflow_pipeline(wf_id, init_state)

    # Should have failed attempt 1, triggered recovery_agent, rolled back, and passed on attempt 2
    assert final_state["retry_count"] >= 1
    assert len(final_state["recovery_attempts"]) >= 1
    assert len(final_state["repair_history"]) >= 2
    assert final_state["validation"]["passed"] is True
    rep_df = pd.read_csv(final_state["repaired_file_path"])
    assert rep_df.duplicated().sum() == 0


def test_human_approval_pause_and_resume(tmp_path: Path, monkeypatch):
    _setup_temp_env(tmp_path, monkeypatch)
    df, manifest = generate_housing_demo_dataset(seed=11, n_rows=120)
    raw_path = tmp_path / "uploads" / "approval_demo.csv"
    df.to_csv(raw_path, index=False)

    prof = profile_dataframe(df, target_column="sale_price")
    db.save_dataset("ds_app", "approval_demo.csv", str(raw_path), True, prof["rows"], prof["columns"], prof, manifest)

    wf_id = f"wf_{uuid.uuid4().hex[:8]}"
    init_statuses = {a: "pending" for a in AGENT_ORDER}
    init_state = {
        "workflow_id": wf_id,
        "dataset_id": "ds_app",
        "dataset_name": "approval_demo.csv",
        "raw_file_path": str(raw_path),
        "target_column": "sale_price",
        "task_type": "regression",
        "require_approval": True,
        "approval_granted": False,
        "max_retries": 2,
        "retry_count": 0,
        "force_recovery_test": False,
        "resume_from_repair": False,
        "agent_statuses": init_statuses,
    }
    db.create_workflow(wf_id, "ds_app", "approval_demo.csv", "sale_price", "regression", True, 2, init_statuses, init_state)

    paused_state = run_workflow_pipeline(wf_id, init_state)
    assert paused_state["status"] == "awaiting_approval"
    assert paused_state["agent_statuses"]["diagnosis_agent"] == "completed"
    assert paused_state["agent_statuses"]["repair_agent"] == "pending"

    # Resume with approval
    resumed_input = {
        **paused_state,
        "approval_granted": True,
        "resume_from_repair": True,
    }
    completed_state = run_workflow_pipeline(wf_id, resumed_input)
    assert completed_state["status"] == "completed"
    assert completed_state["agent_statuses"]["report_agent"] == "completed"
    assert completed_state["validation"]["passed"] is True
