"""Shared LangGraph state definition for the 10-agent DEEPFIX++ pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


AGENT_ORDER = [
    "manager_agent",
    "workflow_analyzer_agent",
    "detection_agent",
    "research_rag_agent",
    "diagnosis_agent",
    "repair_agent",
    "validation_agent",
    "recovery_agent",
    "improvement_agent",
    "report_agent",
]


class DeepFixState(TypedDict, total=False):
    workflow_id: str
    dataset_id: str
    dataset_name: str
    raw_file_path: str
    working_file_path: str
    repaired_file_path: str
    target_column: Optional[str]
    task_type: str

    require_approval: bool
    approval_granted: bool
    approved_issue_ids: List[str]
    strategy_overrides: Dict[str, str]

    max_retries: int
    retry_count: int
    force_recovery_test: bool
    resume_from_repair: bool

    status: str
    current_agent: str
    agent_statuses: Dict[str, str]
    error: Optional[str]

    # Analysis & profiling
    profile_before: Dict[str, Any]
    profile_after: Dict[str, Any]
    quality_before: float
    quality_after: float
    structural_notes: List[str]

    # Detection & RAG & Diagnosis
    detected_issues: List[Dict[str, Any]]
    deepchecks_meta: Dict[str, Any]
    rag_matches: Dict[str, List[Dict[str, Any]]]
    diagnosis: List[Dict[str, Any]]
    repair_plan: List[Dict[str, Any]]

    # Repair & Checkpoints
    repairs: List[Dict[str, Any]]
    repair_history: List[Dict[str, Any]]
    dataset_comparison: Dict[str, Any]
    checkpoints: List[Dict[str, Any]]

    # Validation & Recovery
    validation: Dict[str, Any]
    recovery_attempts: List[Dict[str, Any]]

    # Improvement, ML Eval, Explainability, Final Report
    recommendations: List[Dict[str, Any]]
    model_evaluation: Dict[str, Any]
    baseline_comparison: Dict[str, Any]
    explainable_ai: List[Dict[str, Any]]
    audit_trail: List[Dict[str, Any]]
    final_report: Dict[str, Any]
