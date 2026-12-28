"""Report export utilities supporting JSON, CSV, and PDF."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict


def export_report_json(report: Dict[str, Any]) -> bytes:
    return json.dumps(report, indent=2, default=str).encode("utf-8")


def export_report_csv(report: Dict[str, Any]) -> bytes:
    """Flatten detected issues, diagnosis, and repair actions into a clean CSV summary."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "issue_id",
            "issue_name",
            "category",
            "affected_column",
            "affected_records",
            "severity",
            "root_cause",
            "selected_strategy",
            "repair_status",
            "rows_modified",
            "validation_passed",
        ]
    )

    diag_map = {d["issue_id"]: d for d in report.get("diagnosis", [])}
    repair_map = {r["issue_id"]: r for r in report.get("repairs", [])}
    val_passed = (report.get("validation") or {}).get("passed", False)

    for issue in report.get("detected_issues", []):
        iid = issue["issue_id"]
        diag = diag_map.get(iid, {})
        rep = repair_map.get(iid, {})
        writer.writerow(
            [
                iid,
                issue.get("issue_name", ""),
                issue.get("category", ""),
                issue.get("affected_column", ""),
                issue.get("affected_records", 0),
                issue.get("severity", ""),
                diag.get("root_cause", ""),
                diag.get("selected_strategy", ""),
                rep.get("status", "not_executed"),
                rep.get("rows_modified", 0),
                val_passed,
            ]
        )

    return output.getvalue().encode("utf-8")


def export_report_pdf(report: Dict[str, Any]) -> bytes:
    """Generate a clean, structured PDF summary report using fpdf2."""
    from fpdf import FPDF, XPos, YPos

    def _safe_txt(val: Any) -> str:
        return str(val).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    w = pdf.epw

    def write_heading(text: str, size: int = 12) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", size)
        pdf.cell(w, 8, _safe_txt(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def write_body(text: str, size: int = 9) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", size)
        pdf.multi_cell(w, 5, _safe_txt(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    write_heading("Crewmind ML Workflow Quality & Repair Report", size=15)
    write_body(
        f"Workflow ID: {report.get('workflow_id', 'N/A')} | Dataset: {report.get('dataset_name', 'N/A')}\n"
        f"Final Status: {report.get('final_status', 'N/A')} | Task Type: {report.get('task_type', 'N/A')} | Target: {report.get('target_column', 'N/A')}",
        size=10,
    )
    pdf.ln(3)

    ds_summary = report.get("dataset_summary", {})
    write_heading("1. Dataset & Quality Summary")
    write_body(
        f"Original Shape: {ds_summary.get('rows_before')} rows x {ds_summary.get('columns_before')} cols | "
        f"Repaired Shape: {ds_summary.get('rows_after')} rows x {ds_summary.get('columns_after')} cols\n"
        f"Quality Score: {ds_summary.get('quality_before')} -> {ds_summary.get('quality_after')}",
        size=10,
    )
    pdf.ln(2)

    write_heading(f"2. Detected Issues ({len(report.get('detected_issues', []))})")
    for idx, issue in enumerate(report.get("detected_issues", [])[:20], start=1):
        write_body(
            f"{idx}. [{issue.get('severity', '').upper()}] {issue.get('issue_name')} "
            f"(col={issue.get('affected_column')}, records={issue.get('affected_records')})"
        )
    pdf.ln(2)

    write_heading("3. Repairs Executed")
    for rep in report.get("repairs", [])[:20]:
        write_body(
            f"- {rep.get('strategy')} on '{rep.get('column')}': {rep.get('status')} "
            f"(modified={rep.get('rows_modified', 0)}): {rep.get('summary', '')}"
        )
    pdf.ln(2)

    val = report.get("validation", {})
    write_heading("4. Validation & Recovery")
    write_body(
        f"Validation Passed: {val.get('passed')} | Passed Checks: {len(val.get('passed_checks', []))} | "
        f"Failed Checks: {len(val.get('failed_checks', []))} | Recovery Attempts: {len(report.get('recovery_attempts', []))}",
        size=10,
    )
    pdf.ln(2)

    ml_eval = report.get("model_evaluation", {})
    write_heading("5. Machine Learning Evaluation")
    if ml_eval.get("evaluatable"):
        before_m = (ml_eval.get("before") or {}).get("metrics", {})
        after_m = (ml_eval.get("after") or {}).get("metrics", {})
        write_body(f"Before Repair: {before_m}\nAfter Repair: {after_m}", size=10)
    else:
        write_body(f"Not evaluated: {ml_eval.get('reason', 'N/A')}", size=10)

    return bytes(pdf.output())
