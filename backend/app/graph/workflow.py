"""LangGraph StateGraph assembly, conditional routing, and execution helpers."""

from __future__ import annotations

import logging
import traceback
from typing import Any, Dict
from langgraph.graph import END, START, StateGraph

from app import db
from app.graph.agents import (
    detection_agent,
    diagnosis_agent,
    improvement_agent,
    manager_agent,
    recovery_agent,
    repair_agent,
    report_agent,
    research_rag_agent,
    validation_agent,
    workflow_analyzer_agent,
)
from app.graph.state import AGENT_ORDER, DeepFixState

logger = logging.getLogger(__name__)


def _route_after_manager(state: DeepFixState) -> str:
    if state.get("resume_from_repair"):
        return "repair_agent"
    return "workflow_analyzer_agent"


def _route_after_diagnosis(state: DeepFixState) -> str:
    if state.get("require_approval") and not state.get("approval_granted"):
        return END
    return "repair_agent"


def _route_after_validation(state: DeepFixState) -> str:
    val = state.get("validation") or {}
    passed = bool(val.get("passed", False))
    retry = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 2))
    if not passed and retry < max_retries:
        return "recovery_agent"
    return "improvement_agent"


def build_deepfix_graph():
    """Compile the 10-agent LangGraph StateGraph with conditional approval & recovery edges."""
    builder = StateGraph(DeepFixState)

    builder.add_node("manager_agent", manager_agent)
    builder.add_node("workflow_analyzer_agent", workflow_analyzer_agent)
    builder.add_node("detection_agent", detection_agent)
    builder.add_node("research_rag_agent", research_rag_agent)
    builder.add_node("diagnosis_agent", diagnosis_agent)
    builder.add_node("repair_agent", repair_agent)
    builder.add_node("validation_agent", validation_agent)
    builder.add_node("recovery_agent", recovery_agent)
    builder.add_node("improvement_agent", improvement_agent)
    builder.add_node("report_agent", report_agent)

    builder.add_edge(START, "manager_agent")
    builder.add_conditional_edges(
        "manager_agent",
        _route_after_manager,
        {
            "workflow_analyzer_agent": "workflow_analyzer_agent",
            "repair_agent": "repair_agent",
        },
    )
    builder.add_edge("workflow_analyzer_agent", "detection_agent")
    builder.add_edge("detection_agent", "research_rag_agent")
    builder.add_edge("research_rag_agent", "diagnosis_agent")
    builder.add_conditional_edges(
        "diagnosis_agent",
        _route_after_diagnosis,
        {
            "repair_agent": "repair_agent",
            END: END,
        },
    )
    builder.add_edge("repair_agent", "validation_agent")
    builder.add_conditional_edges(
        "validation_agent",
        _route_after_validation,
        {
            "recovery_agent": "recovery_agent",
            "improvement_agent": "improvement_agent",
        },
    )
    builder.add_edge("recovery_agent", "repair_agent")
    builder.add_edge("improvement_agent", "report_agent")
    builder.add_edge("report_agent", END)

    return builder.compile()


DEEPFIX_GRAPH = build_deepfix_graph()


def run_workflow_pipeline(workflow_id: str, initial_state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the compiled LangGraph pipeline synchronously (called from FastAPI background task or tests)."""
    try:
        final_state = DEEPFIX_GRAPH.invoke(initial_state, config={"recursion_limit": 50})
        db.update_workflow(
            workflow_id,
            status=final_state.get("status", "completed"),
            current_agent=final_state.get("current_agent", "report_agent"),
            target_column=final_state.get("target_column"),
            task_type=final_state.get("task_type"),
            retry_count=final_state.get("retry_count", 0),
            agent_statuses=final_state.get("agent_statuses"),
            state=final_state,
            repaired_file_path=final_state.get("repaired_file_path"),
        )
        return final_state
    except Exception as exc:
        logger.exception("Workflow %s failed", workflow_id)
        wf = db.get_workflow(workflow_id)
        statuses = (wf or {}).get("agent_statuses") or {a: "pending" for a in AGENT_ORDER}
        cur = (wf or {}).get("current_agent") or "manager_agent"
        statuses[cur] = "failed"
        err_msg = f"{type(exc).__name__}: {exc}"
        db.append_agent_log(workflow_id, cur, f"Execution failure: {err_msg}", level="ERROR", details={"traceback": traceback.format_exc()[-1000:]})
        db.update_workflow(workflow_id, status="failed", agent_statuses=statuses, error=err_msg)
        raise
