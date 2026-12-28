"""Pydantic models for API contracts and shared data structures."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class WorkflowStartRequest(BaseModel):
    dataset_id: str
    target_column: Optional[str] = None
    require_approval: bool = False
    max_retries: int = Field(default=2, ge=0, le=5)
    force_recovery_test: bool = False


class ApprovalActionRequest(BaseModel):
    approved_issue_ids: Optional[List[str]] = None
    approve_all: bool = True
    strategy_overrides: Dict[str, str] = Field(default_factory=dict)


class RollbackRequest(BaseModel):
    checkpoint_id: str


class DatasetUploadResponse(BaseModel):
    dataset_id: str
    filename: str
    is_demo: bool = False
    rows: int
    columns: int
    column_names: List[str]
    dtypes: Dict[str, str]
    suggested_target: Optional[str] = None
    task_type: str
    preview: List[Dict[str, Any]]
    profile: Dict[str, Any]
    injected_manifest: Optional[List[Dict[str, Any]]] = None


class WorkflowStatusResponse(BaseModel):
    workflow_id: str
    dataset_id: str
    dataset_name: str
    target_column: Optional[str]
    task_type: Optional[str]
    status: str
    current_agent: Optional[str]
    require_approval: bool
    retry_count: int
    max_retries: int
    agent_statuses: Dict[str, str]
    created_at: str
    updated_at: str
    error: Optional[str] = None
    summary: Dict[str, Any] = Field(default_factory=dict)
