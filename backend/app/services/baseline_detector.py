"""Detection-only research baseline for experimental comparison with Crewmind."""

from __future__ import annotations

from typing import Any, Dict, List


def compute_detection_only_baseline(
    detected_issues: List[Dict[str, Any]],
    quality_before: float,
    quality_after: float,
    ml_eval: Dict[str, Any],
    issues_repaired_count: int,
) -> Dict[str, Any]:
    """
    Construct a transparent comparison between a detection-only baseline (flags issues, performs 0 repairs)
    and the Crewmind multi-agent repair pipeline using observed metrics only.
    """
    baseline_metrics = None
    deepfix_metrics = None
    if ml_eval.get("evaluatable"):
        baseline_metrics = (ml_eval.get("before") or {}).get("metrics")
        deepfix_metrics = (ml_eval.get("after") or {}).get("metrics")

    return {
        "baseline_name": "Detection-Only Baseline (No Automated Repair)",
        "baseline_summary": {
            "issues_detected": len(detected_issues),
            "issues_repaired": 0,
            "resolution_rate_pct": 0.0,
            "quality_score": quality_before,
            "ml_metrics": baseline_metrics,
        },
        "crewmind_summary": {
            "issues_detected": len(detected_issues),
            "issues_repaired": issues_repaired_count,
            "resolution_rate_pct": round((issues_repaired_count / max(len(detected_issues), 1)) * 100.0, 2)
            if detected_issues
            else 100.0,
            "quality_score": quality_after,
            "quality_delta": round(quality_after - quality_before, 2),
            "ml_metrics": deepfix_metrics,
        },
    }
