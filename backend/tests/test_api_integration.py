"""End-to-end FastAPI API integration tests."""

import io
from pathlib import Path
from fastapi.testclient import TestClient

from app import config, db
from app.main import app


def test_full_api_workflow_and_exports(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "REPAIRED_DIR", tmp_path / "repaired")
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "crewmind_api.db")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "crewmind_api.db")
    import app.main as main_mod
    import app.graph.agents as agents_mod

    monkeypatch.setattr(main_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(agents_mod, "REPAIRED_DIR", tmp_path / "repaired")
    monkeypatch.setattr(agents_mod, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    config.ensure_directories()
    db.init_db()

    client = TestClient(app)

    # 1. Health check
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # 2. Demo dataset
    r = client.post("/api/datasets/demo")
    assert r.status_code == 200
    demo_ds = r.json()
    assert demo_ds["is_demo"] is True
    assert demo_ds["suggested_target"] == "sale_price"

    # 3. CSV Upload (Classification dataset)
    csv_content = "f1,f2,cat,label\n1.0,2.0,red,yes\n1.0,2.0,red,yes\n2.5,,RED ,no\n3.1,4.0,blue,yes\n" * 10
    r = client.post(
        "/api/datasets/upload",
        files={"file": ("clf_test.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")},
    )
    assert r.status_code == 200
    clf_ds = r.json()
    assert clf_ds["task_type"] == "classification"

    # 4. Run demo workflow synchronously
    r = client.post(
        "/api/workflows/start?sync=true",
        json={"dataset_id": demo_ds["dataset_id"], "target_column": "sale_price", "require_approval": False},
    )
    assert r.status_code == 200
    wf_id = r.json()["workflow_id"]

    # 5. Check all workflow endpoints
    assert client.get(f"/api/workflows/{wf_id}/status").json()["status"] == "completed"
    assert len(client.get(f"/api/workflows/{wf_id}/logs").json()["logs"]) >= 10
    assert len(client.get(f"/api/workflows/{wf_id}/issues").json()["issues"]) >= 5
    assert len(client.get(f"/api/workflows/{wf_id}/diagnosis").json()["diagnosis"]) >= 5
    rep_resp = client.get(f"/api/workflows/{wf_id}/repairs").json()
    assert len(rep_resp["repairs"]) >= 1
    assert rep_resp["model_evaluation"]["evaluatable"] is True
    val_resp = client.get(f"/api/workflows/{wf_id}/validation").json()
    assert val_resp["validation"]["passed"] is True
    assert len(client.get(f"/api/workflows/{wf_id}/improvements").json()["recommendations"]) >= 1
    assert client.get(f"/api/workflows/{wf_id}/report").json()["ready"] is True

    # 6. Export JSON, CSV, PDF + download repaired CSV
    assert client.get(f"/api/workflows/{wf_id}/report/export?format=json").status_code == 200
    assert client.get(f"/api/workflows/{wf_id}/report/export?format=csv").status_code == 200
    pdf_r = client.get(f"/api/workflows/{wf_id}/report/export?format=pdf")
    assert pdf_r.status_code == 200
    assert pdf_r.content.startswith(b"%PDF")

    dl_r = client.get(f"/api/workflows/{wf_id}/download")
    assert dl_r.status_code == 200
    assert len(dl_r.content) > 100

    # 7. Dashboard & History
    ov = client.get("/api/dashboard/overview").json()
    assert ov["total_workflows"] >= 1
    hist = client.get("/api/workflows").json()
    assert any(h["workflow_id"] == wf_id for h in hist)
