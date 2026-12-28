"""FastAPI backend for Crewmind."""

from __future__ import annotations

from contextlib import asynccontextmanager
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from app import db
from app.config import CORS_ORIGINS, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, UPLOADS_DIR, ensure_directories
from app.graph.state import AGENT_ORDER
from app.graph.workflow import run_workflow_pipeline
from app.models import ApprovalActionRequest, DatasetUploadResponse, RollbackRequest, WorkflowStartRequest
from app.services.demo_data import generate_housing_demo_dataset
from app.services.llm_client import llm_is_configured
from app.services.profiling import load_dataframe, profile_dataframe
from app.services.report_export import export_report_csv, export_report_json, export_report_pdf


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_directories()
    db.init_db()
    yield


app = FastAPI(
    title="Crewmind API",
    description="Agentic AI-Based ML Workflow Bug Detection, Diagnosis, Automatic Repair and Improvement System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_wf_or_404(workflow_id: str) -> Dict[str, Any]:
    wf = db.get_workflow(workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id}' not found.")
    return wf


def _get_ds_or_404(dataset_id: str) -> Dict[str, Any]:
    ds = db.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return ds


# ---------------------------------------------------------------------------
# Health & Dashboard Overview
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Crewmind",
        "llm_configured": llm_is_configured(),
        "agents": AGENT_ORDER,
    }


@app.get("/api/dashboard/overview")
def dashboard_overview() -> Dict[str, Any]:
    workflows = db.list_workflows()
    datasets = db.list_datasets()

    total_workflows = len(workflows)
    issues_detected = 0
    issues_repaired = 0
    validated_count = 0
    completed_count = 0
    quality_scores_before: List[float] = []
    quality_scores_after: List[float] = []

    recent_executions: List[Dict[str, Any]] = []
    for wf in workflows:
        st = wf.get("state") or {}
        det = st.get("detected_issues") or []
        reps = st.get("repairs") or []
        val = st.get("validation") or {}
        repaired_in_wf = sum(1 for r in reps if r.get("status") == "applied" and r.get("rows_modified", 0) > 0)

        issues_detected += len(det)
        issues_repaired += repaired_in_wf
        if wf["status"] in ("completed", "completed_with_warnings"):
            completed_count += 1
        if val.get("passed"):
            validated_count += 1

        if st.get("quality_before") is not None:
            quality_scores_before.append(float(st["quality_before"]))
        if st.get("quality_after") is not None:
            quality_scores_after.append(float(st["quality_after"]))

        if len(recent_executions) < 8:
            recent_executions.append(
                {
                    "workflow_id": wf["workflow_id"],
                    "dataset_name": wf["dataset_name"],
                    "status": wf["status"],
                    "task_type": wf.get("task_type"),
                    "issues_detected": len(det),
                    "issues_repaired": repaired_in_wf,
                    "validation_passed": val.get("passed"),
                    "quality_before": st.get("quality_before"),
                    "quality_after": st.get("quality_after"),
                    "created_at": wf["created_at"],
                }
            )

    return {
        "total_datasets": len(datasets),
        "total_workflows": total_workflows,
        "issues_detected": issues_detected,
        "issues_repaired": issues_repaired,
        "validation_success_rate": round((validated_count / completed_count) * 100.0, 1) if completed_count else 0.0,
        "avg_quality_before": round(sum(quality_scores_before) / len(quality_scores_before), 2) if quality_scores_before else None,
        "avg_quality_after": round(sum(quality_scores_after) / len(quality_scores_after), 2) if quality_scores_after else None,
        "recent_executions": recent_executions,
    }


# ---------------------------------------------------------------------------
# Dataset Upload, Demo Dataset, Profiling
# ---------------------------------------------------------------------------
@app.post("/api/datasets/upload", response_model=DatasetUploadResponse)
async def upload_dataset(file: UploadFile = File(...), target_column: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".csv", ".xlsx", ".xls"):
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload a .csv, .xlsx, or .xls file.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB upload limit.")

    ensure_directories()
    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    safe_name = Path(file.filename).name
    dest_path = UPLOADS_DIR / f"{dataset_id}{suffix}"
    dest_path.write_bytes(content)

    try:
        df = load_dataframe(dest_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to parse dataset: {exc}")

    if df.empty or df.shape[1] < 2:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Dataset must contain at least 1 row and 2 columns.")

    profile = profile_dataframe(df, target_column)
    db.save_dataset(
        dataset_id=dataset_id,
        filename=safe_name,
        file_path=str(dest_path),
        is_demo=False,
        rows=profile["rows"],
        columns=profile["columns"],
        profile=profile,
    )

    return {
        "dataset_id": dataset_id,
        "filename": safe_name,
        "is_demo": False,
        "rows": profile["rows"],
        "columns": profile["columns"],
        "column_names": profile["column_names"],
        "dtypes": profile["dtypes"],
        "suggested_target": profile["suggested_target"],
        "task_type": profile["task_type"],
        "preview": profile["preview"],
        "profile": profile,
        "injected_manifest": None,
    }


@app.post("/api/datasets/demo", response_model=DatasetUploadResponse)
def load_demo_dataset() -> Dict[str, Any]:
    ensure_directories()
    df, manifest = generate_housing_demo_dataset(seed=42, n_rows=240)
    dataset_id = f"ds_demo_{uuid.uuid4().hex[:8]}"
    filename = "housing_demo_corrupted.csv"
    dest_path = UPLOADS_DIR / f"{dataset_id}.csv"
    df.to_csv(dest_path, index=False)

    profile = profile_dataframe(df, target_column="sale_price")
    db.save_dataset(
        dataset_id=dataset_id,
        filename=filename,
        file_path=str(dest_path),
        is_demo=True,
        rows=profile["rows"],
        columns=profile["columns"],
        profile=profile,
        injected_manifest=manifest,
    )

    return {
        "dataset_id": dataset_id,
        "filename": filename,
        "is_demo": True,
        "rows": profile["rows"],
        "columns": profile["columns"],
        "column_names": profile["column_names"],
        "dtypes": profile["dtypes"],
        "suggested_target": profile["suggested_target"],
        "task_type": profile["task_type"],
        "preview": profile["preview"],
        "profile": profile,
        "injected_manifest": manifest,
    }


@app.get("/api/datasets/{dataset_id}/profile")
def get_dataset_profile(dataset_id: str, target_column: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    ds = _get_ds_or_404(dataset_id)
    if target_column:
        df = load_dataframe(Path(ds["file_path"]))
        profile = profile_dataframe(df, target_column=target_column)
    else:
        profile = ds["profile"]
    return {
        "dataset_id": ds["dataset_id"],
        "filename": ds["filename"],
        "is_demo": ds["is_demo"],
        "profile": profile,
        "injected_manifest": ds.get("injected_manifest"),
    }


# ---------------------------------------------------------------------------
# Workflow Execution, Approval, Rollback, Status, Agent Logs
# ---------------------------------------------------------------------------
@app.post("/api/workflows/start")
def start_workflow(
    req: WorkflowStartRequest,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False, description="Run synchronously when true (useful for tests)"),
) -> Dict[str, Any]:
    ds = _get_ds_or_404(req.dataset_id)
    profile = ds["profile"]
    target_col = req.target_column or profile.get("suggested_target")
    if target_col and target_col not in profile["column_names"]:
        raise HTTPException(status_code=400, detail=f"Target column '{target_col}' does not exist in dataset.")

    workflow_id = f"wf_{uuid.uuid4().hex[:10]}"
    initial_statuses = {a: "pending" for a in AGENT_ORDER}
    initial_state = {
        "workflow_id": workflow_id,
        "dataset_id": ds["dataset_id"],
        "dataset_name": ds["filename"],
        "raw_file_path": ds["file_path"],
        "target_column": target_col,
        "task_type": profile.get("task_type", "regression"),
        "require_approval": req.require_approval,
        "approval_granted": False,
        "max_retries": req.max_retries,
        "retry_count": 0,
        "force_recovery_test": req.force_recovery_test,
        "resume_from_repair": False,
        "agent_statuses": initial_statuses,
    }

    db.create_workflow(
        workflow_id=workflow_id,
        dataset_id=ds["dataset_id"],
        dataset_name=ds["filename"],
        target_column=target_col,
        task_type=profile.get("task_type", "regression"),
        require_approval=req.require_approval,
        max_retries=req.max_retries,
        agent_statuses=initial_statuses,
        initial_state=initial_state,
    )

    if sync:
        run_workflow_pipeline(workflow_id, initial_state)
    else:
        background_tasks.add_task(run_workflow_pipeline, workflow_id, initial_state)

    return {"workflow_id": workflow_id, "status": "pending" if not sync else db.get_workflow(workflow_id)["status"]}


@app.post("/api/workflows/{workflow_id}/approve")
def approve_and_resume_workflow(
    workflow_id: str,
    req: ApprovalActionRequest,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False),
) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    if wf["status"] != "awaiting_approval":
        raise HTTPException(status_code=400, detail=f"Workflow is '{wf['status']}', not 'awaiting_approval'.")

    state = dict(wf["state"])
    state["approval_granted"] = True
    state["resume_from_repair"] = True
    state["strategy_overrides"] = req.strategy_overrides or {}
    if not req.approve_all and req.approved_issue_ids is not None:
        state["approved_issue_ids"] = req.approved_issue_ids
    else:
        state["approved_issue_ids"] = []

    db.update_workflow(workflow_id, status="running")
    if sync:
        run_workflow_pipeline(workflow_id, state)
    else:
        background_tasks.add_task(run_workflow_pipeline, workflow_id, state)

    return {"workflow_id": workflow_id, "status": "running" if not sync else db.get_workflow(workflow_id)["status"]}


@app.post("/api/workflows/{workflow_id}/rollback")
def rollback_to_checkpoint(workflow_id: str, req: RollbackRequest) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    cp = db.get_checkpoint(req.checkpoint_id)
    if not cp or cp["workflow_id"] != workflow_id:
        raise HTTPException(status_code=404, detail="Checkpoint not found for this workflow.")

    cp_path = Path(cp["file_path"])
    if not cp_path.exists():
        raise HTTPException(status_code=404, detail="Checkpoint CSV file no longer exists on disk.")

    df = load_dataframe(cp_path)
    target_col = wf.get("target_column")
    profile = profile_dataframe(df, target_col)

    state = dict(wf["state"])
    state["working_file_path"] = str(cp_path)
    state["repaired_file_path"] = str(cp_path)
    state["profile_after"] = profile
    state["quality_after"] = profile["quality_score"]
    audit = list(state.get("audit_trail") or [])
    audit.append(
        {
            "timestamp": db.utc_now_iso(),
            "agent": "user_rollback",
            "action": "rollback_checkpoint",
            "detail": f"Restored checkpoint '{cp['label']}' ({cp['checkpoint_id']}); quality={profile['quality_score']}.",
        }
    )
    state["audit_trail"] = audit
    db.append_agent_log(workflow_id, "recovery_agent", f"Manual rollback executed to checkpoint '{cp['label']}' ({cp['checkpoint_id']}).")
    db.update_workflow(workflow_id, state=state, repaired_file_path=str(cp_path))

    return {
        "workflow_id": workflow_id,
        "restored_checkpoint": cp,
        "quality_score": profile["quality_score"],
        "rows": profile["rows"],
        "columns": profile["columns"],
    }


@app.get("/api/workflows")
def list_workflow_history() -> List[Dict[str, Any]]:
    workflows = db.list_workflows()
    items = []
    for wf in workflows:
        st = wf.get("state") or {}
        det = st.get("detected_issues") or []
        reps = st.get("repairs") or []
        val = st.get("validation") or {}
        items.append(
            {
                "workflow_id": wf["workflow_id"],
                "dataset_id": wf["dataset_id"],
                "dataset_name": wf["dataset_name"],
                "target_column": wf.get("target_column"),
                "task_type": wf.get("task_type"),
                "status": wf["status"],
                "current_agent": wf.get("current_agent"),
                "issues_found": len(det),
                "issues_repaired": sum(1 for r in reps if r.get("status") == "applied" and r.get("rows_modified", 0) > 0),
                "validation_passed": val.get("passed"),
                "quality_before": st.get("quality_before"),
                "quality_after": st.get("quality_after"),
                "retry_count": wf.get("retry_count", 0),
                "created_at": wf["created_at"],
                "updated_at": wf["updated_at"],
            }
        )
    return items


@app.get("/api/workflows/{workflow_id}/status")
def workflow_status(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    return {
        "workflow_id": wf["workflow_id"],
        "dataset_id": wf["dataset_id"],
        "dataset_name": wf["dataset_name"],
        "target_column": wf.get("target_column"),
        "task_type": wf.get("task_type"),
        "status": wf["status"],
        "current_agent": wf.get("current_agent"),
        "require_approval": wf["require_approval"],
        "retry_count": wf.get("retry_count", 0),
        "max_retries": wf.get("max_retries", 2),
        "agent_statuses": wf["agent_statuses"],
        "created_at": wf["created_at"],
        "updated_at": wf["updated_at"],
        "error": wf.get("error"),
        "summary": {
            "issues_detected": len(st.get("detected_issues") or []),
            "quality_before": st.get("quality_before"),
            "quality_after": st.get("quality_after"),
            "validation_passed": (st.get("validation") or {}).get("passed"),
        },
    }


@app.get("/api/workflows/{workflow_id}/logs")
def workflow_logs(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    return {
        "workflow_id": workflow_id,
        "status": wf["status"],
        "agent_statuses": wf["agent_statuses"],
        "logs": db.get_agent_logs(workflow_id),
    }


@app.get("/api/workflows/{workflow_id}/issues")
def workflow_issues(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    ds = db.get_dataset(wf["dataset_id"])
    return {
        "workflow_id": workflow_id,
        "issues": st.get("detected_issues") or [],
        "deepchecks_meta": st.get("deepchecks_meta") or {},
        "injected_manifest": ds.get("injected_manifest") if ds else None,
    }


@app.get("/api/workflows/{workflow_id}/diagnosis")
def workflow_diagnosis(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    return {
        "workflow_id": workflow_id,
        "status": wf["status"],
        "require_approval": wf["require_approval"],
        "diagnosis": st.get("diagnosis") or [],
        "rag_matches": st.get("rag_matches") or {},
        "repair_plan": st.get("repair_plan") or [],
        "repairs": st.get("repairs") or [],
        "explainable_ai": st.get("explainable_ai") or [],
    }


@app.get("/api/workflows/{workflow_id}/repairs")
def workflow_repairs(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    return {
        "workflow_id": workflow_id,
        "repairs": st.get("repairs") or [],
        "repair_history": st.get("repair_history") or [],
        "dataset_comparison": st.get("dataset_comparison") or {},
        "model_evaluation": st.get("model_evaluation") or {},
        "baseline_comparison": st.get("baseline_comparison") or {},
        "checkpoints": db.list_checkpoints(workflow_id),
    }


@app.get("/api/workflows/{workflow_id}/validation")
def workflow_validation(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    return {
        "workflow_id": workflow_id,
        "validation": st.get("validation") or {},
        "recovery_attempts": st.get("recovery_attempts") or [],
        "checkpoints": db.list_checkpoints(workflow_id),
        "retry_count": wf.get("retry_count", 0),
        "max_retries": wf.get("max_retries", 2),
    }


@app.get("/api/workflows/{workflow_id}/improvements")
def workflow_improvements(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    return {
        "workflow_id": workflow_id,
        "recommendations": st.get("recommendations") or [],
    }


@app.get("/api/workflows/{workflow_id}/report")
def workflow_report(workflow_id: str) -> Dict[str, Any]:
    wf = _get_wf_or_404(workflow_id)
    st = wf.get("state") or {}
    report = st.get("final_report")
    if not report:
        return {
            "workflow_id": workflow_id,
            "status": wf["status"],
            "ready": False,
            "message": "Report will be available once workflow completes.",
        }
    return {"workflow_id": workflow_id, "ready": True, "report": report}


@app.get("/api/workflows/{workflow_id}/report/export")
def export_workflow_report(
    workflow_id: str,
    format: str = Query(default="json", pattern="^(json|csv|pdf)$"),
) -> Response:
    wf = _get_wf_or_404(workflow_id)
    report = (wf.get("state") or {}).get("final_report")
    if not report:
        raise HTTPException(status_code=400, detail="Final report is not yet generated for this workflow.")

    if format == "json":
        data = export_report_json(report)
        return Response(
            content=data,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="crewmind_{workflow_id}_report.json"'},
        )
    if format == "csv":
        data = export_report_csv(report)
        return Response(
            content=data,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="crewmind_{workflow_id}_report.csv"'},
        )
    data = export_report_pdf(report)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="crewmind_{workflow_id}_report.pdf"'},
    )


@app.get("/api/workflows/{workflow_id}/download")
def download_repaired_dataset(workflow_id: str) -> FileResponse:
    wf = _get_wf_or_404(workflow_id)
    rep_path = wf.get("repaired_file_path")
    if not rep_path or not Path(rep_path).exists():
        raise HTTPException(status_code=404, detail="Repaired dataset not yet available.")
    stem = Path(wf["dataset_name"]).stem
    return FileResponse(
        path=rep_path,
        media_type="text/csv",
        filename=f"{stem}_repaired.csv",
    )
