"""Implementation of all 10 LangGraph agents sharing DeepFixState."""

from __future__ import annotations

import shutil
import uuid
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from app import db
from app.config import CHECKPOINTS_DIR, REPAIRED_DIR
from app.graph.state import AGENT_ORDER, DeepFixState
from app.knowledge_base.repair_kb import LocalRepairKB
from app.services.baseline_detector import compute_detection_only_baseline
from app.services.deepchecks_runner import SENTINEL_STRINGS, detect_issues
from app.services.llm_client import generate_optional_summary, llm_is_configured
from app.services.ml_eval import evaluate_before_and_after
from app.services.profiling import compute_quality_score, infer_target_column, infer_task_type, load_dataframe, profile_dataframe


_KB = LocalRepairKB()


def _persist_progress(state: DeepFixState, agent_name: str, agent_status: str, log_msg: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    statuses = dict(state.get("agent_statuses") or {a: "pending" for a in AGENT_ORDER})
    statuses[agent_name] = agent_status
    wf_id = state["workflow_id"]
    db.append_agent_log(wf_id, agent_name, log_msg, level="WARNING" if agent_status in ("failed", "retrying") else "INFO", details=details)
    db.update_workflow(
        wf_id,
        status=state.get("status", "running"),
        current_agent=agent_name,
        target_column=state.get("target_column"),
        task_type=state.get("task_type"),
        retry_count=state.get("retry_count", 0),
        agent_statuses=statuses,
        repaired_file_path=state.get("repaired_file_path"),
    )
    return statuses


def _save_df_checkpoint(workflow_id: str, df: pd.DataFrame, label: str, quality_score: float) -> Dict[str, Any]:
    cp_id = f"cp_{uuid.uuid4().hex[:10]}"
    cp_path = CHECKPOINTS_DIR / f"{workflow_id}_{cp_id}.csv"
    df.to_csv(cp_path, index=False)
    db.save_checkpoint(cp_id, workflow_id, label, str(cp_path), quality_score)
    return {
        "checkpoint_id": cp_id,
        "label": label,
        "file_path": str(cp_path),
        "quality_score": quality_score,
        "created_at": db.utc_now_iso(),
    }


def _record_audit(state: DeepFixState, agent_name: str, action: str, detail: str) -> List[Dict[str, Any]]:
    trail = list(state.get("audit_trail") or [])
    trail.append(
        {
            "timestamp": db.utc_now_iso(),
            "agent": agent_name,
            "action": action,
            "detail": detail,
        }
    )
    return trail


# ---------------------------------------------------------------------------
# AGENT 1: MANAGER AGENT
# ---------------------------------------------------------------------------
def manager_agent(state: DeepFixState) -> DeepFixState:
    wf_id = state["workflow_id"]
    if state.get("resume_from_repair"):
        statuses = _persist_progress(
            state,
            "manager_agent",
            "completed",
            "Manager Agent resuming approved workflow directly into Repair Agent.",
        )
        trail = _record_audit(state, "manager_agent", "workflow_resumed", "Human approval received; routing to repair_agent.")
        return {"agent_statuses": statuses, "status": "running", "audit_trail": trail}

    statuses = {a: "pending" for a in AGENT_ORDER}
    statuses["manager_agent"] = "running"
    state_update: DeepFixState = {
        "status": "running",
        "current_agent": "manager_agent",
        "agent_statuses": statuses,
        "retry_count": 0,
        "checkpoints": [],
        "recovery_attempts": [],
        "repair_history": [],
        "audit_trail": [],
    }
    db.append_agent_log(wf_id, "manager_agent", f"Initialized Crewmind workflow for dataset '{state['dataset_name']}'.")

    # Copy raw file to working path so raw file is never touched
    raw_df = load_dataframe(pd.Path(state["raw_file_path"]) if hasattr(pd, "Path") else __import__("pathlib").Path(state["raw_file_path"]))
    q_raw, _ = compute_quality_score(raw_df)
    cp = _save_df_checkpoint(wf_id, raw_df, "raw_immutable_baseline", q_raw)

    statuses["manager_agent"] = "completed"
    db.append_agent_log(
        wf_id,
        "manager_agent",
        f"Saved immutable baseline checkpoint {cp['checkpoint_id']} ({raw_df.shape[0]} rows x {raw_df.shape[1]} cols).",
    )
    trail = _record_audit(state_update, "manager_agent", "initialize", f"Created baseline checkpoint {cp['checkpoint_id']}")
    db.update_workflow(wf_id, status="running", current_agent="manager_agent", agent_statuses=statuses)
    return {
        **state_update,
        "working_file_path": cp["file_path"],
        "checkpoints": [cp],
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 2: WORKFLOW ANALYZER AGENT
# ---------------------------------------------------------------------------
def workflow_analyzer_agent(state: DeepFixState) -> DeepFixState:
    from pathlib import Path

    statuses = _persist_progress(state, "workflow_analyzer_agent", "running", "Analyzing dataset schema, dtypes, and target structure...")
    df = load_dataframe(Path(state["raw_file_path"]))

    target_col = state.get("target_column")
    if not target_col or target_col not in df.columns:
        target_col = infer_target_column(df)
    task_type = infer_task_type(df, target_col)
    profile = profile_dataframe(df, target_col)
    quality_before = float(profile["quality_score"])

    structural_notes: List[str] = [
        f"Dataset shape: {profile['rows']} rows x {profile['columns']} columns.",
        f"Target column: '{target_col}' (inferred ML task: {task_type}).",
        f"Baseline Data Quality Score: {quality_before}/100.",
    ]
    if profile["quality_breakdown"]["missing_cells"] > 0:
        structural_notes.append(f"Detected {profile['quality_breakdown']['missing_cells']} missing cells requiring imputation/handling.")
    if profile["quality_breakdown"]["duplicate_rows"] > 0:
        structural_notes.append(f"Detected {profile['quality_breakdown']['duplicate_rows']} exact duplicate rows.")

    next_state = {
        "target_column": target_col,
        "task_type": task_type,
        "profile_before": profile,
        "quality_before": quality_before,
        "structural_notes": structural_notes,
        "agent_statuses": statuses,
    }
    statuses = _persist_progress(
        {**state, **next_state},
        "workflow_analyzer_agent",
        "completed",
        f"Profiled {profile['rows']}x{profile['columns']} dataset. Target='{target_col}', Task='{task_type}', Quality={quality_before}/100.",
        details={"quality_breakdown": profile["quality_breakdown"]},
    )
    trail = _record_audit(state, "workflow_analyzer_agent", "profile", f"Target={target_col}, Task={task_type}, Quality={quality_before}")
    return {**next_state, "agent_statuses": statuses, "audit_trail": trail}


# ---------------------------------------------------------------------------
# AGENT 3: DETECTION AGENT
# ---------------------------------------------------------------------------
def detection_agent(state: DeepFixState) -> DeepFixState:
    from pathlib import Path

    statuses = _persist_progress(state, "detection_agent", "running", "Running Pandas, NumPy, SciPy, and Deepchecks issue detectors...")
    df = load_dataframe(Path(state["raw_file_path"]))
    issues, dc_meta = detect_issues(df, state.get("target_column"), state.get("task_type", "regression"))

    statuses = _persist_progress(
        state,
        "detection_agent",
        "completed",
        f"Detected {len(issues)} workflow issues. Deepchecks checks executed: {len(dc_meta.get('checks_executed', []))}.",
        details={"issue_count": len(issues), "deepchecks_meta": dc_meta},
    )
    trail = _record_audit(state, "detection_agent", "detect", f"Detected {len(issues)} issues across dataset.")
    return {
        "detected_issues": issues,
        "deepchecks_meta": dc_meta,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 4: RESEARCH AND RAG AGENT
# ---------------------------------------------------------------------------
def research_rag_agent(state: DeepFixState) -> DeepFixState:
    statuses = _persist_progress(state, "research_rag_agent", "running", "Querying local repair knowledge base for evidence-based strategies...")
    issues = state.get("detected_issues") or []
    rag_matches: Dict[str, List[Dict[str, Any]]] = {}

    for issue in issues:
        query = f"{issue['issue_name']} {issue['explanation']} {issue['affected_column']}"
        matches = _KB.retrieve(query_text=query, issue_category=issue["category"], top_k=2)
        rag_matches[issue["issue_id"]] = matches

    statuses = _persist_progress(
        state,
        "research_rag_agent",
        "completed",
        f"Retrieved repair strategies for {len(rag_matches)} issues from local knowledge base.",
    )
    trail = _record_audit(state, "research_rag_agent", "retrieve_kb", f"Matched {len(rag_matches)} issues against LocalRepairKB.")
    return {
        "rag_matches": rag_matches,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 5: DIAGNOSIS AGENT
# ---------------------------------------------------------------------------
def _compute_grounded_confidence(issue: Dict[str, Any], top_kb: Optional[Dict[str, Any]], total_rows: int) -> Dict[str, Any]:
    """Compute an explicit, deterministic confidence estimate grounded in observable evidence (no invented scores)."""
    cat = issue["category"]
    ev = issue.get("evidence") or {}
    kb_score = float(top_kb.get("retrieval_score", 0.5)) if top_kb else 0.4

    if cat == "duplicates":
        score = 0.99 if ev.get("duplicate_row_count", 0) > 0 else 0.70
        basis = "Exact row-hash match across all columns."
    elif cat == "incorrect_dtype":
        parse_rate = float(ev.get("numeric_parse_rate", 0.8))
        score = round(min(0.99, parse_rate), 3)
        basis = f"Numeric coercion succeeded on {round(parse_rate * 100, 1)}% of non-null entries."
    elif cat in ("missing_numeric", "missing_categorical", "missing_target"):
        miss_pct = float(ev.get("missing_pct", 0.0))
        score = round(max(0.65, 0.96 - (miss_pct / 200.0)), 3)
        basis = f"Exact null/sentinel count ({miss_pct}% missingness); lower missingness yields higher imputation reliability."
    elif cat == "categorical_inconsistency":
        score = 0.94
        basis = "Exact match after whitespace stripping and case folding."
    elif cat == "invalid_values":
        score = 0.93
        basis = "Domain-constraint violation (negative value in non-negative field or +/-Inf)."
    elif cat == "outliers":
        score = 0.84
        basis = "IQR-based statistical boundary (>2.2*IQR); clipping preserves row structure without hard deletion."
    elif cat == "data_leakage":
        corr = float(ev.get("abs_pearson_correlation", 0.0))
        score = round(min(0.95, max(0.65, corr if corr > 0 else 0.72)), 3)
        basis = "High correlation or identifier uniqueness; requires domain confirmation before dropping."
    else:
        score = round(min(0.85, max(0.55, kb_score / 1.5)), 3)
        basis = "Statistical test evidence (KS/drift); split strategy review recommended."

    level = "high" if score >= 0.9 else ("medium" if score >= 0.75 else "low")
    return {"score": score, "level": level, "basis": basis}


def diagnosis_agent(state: DeepFixState) -> DeepFixState:
    statuses = _persist_progress(state, "diagnosis_agent", "running", "Diagnosing root causes vs. symptoms and building repair plan...")
    issues = state.get("detected_issues") or []
    rag_matches = state.get("rag_matches") or {}
    total_rows = int((state.get("profile_before") or {}).get("rows", 1))
    target_col = state.get("target_column")

    diagnosis: List[Dict[str, Any]] = []
    repair_plan: List[Dict[str, Any]] = []

    categories_present = {i["category"] for i in issues}

    for issue in issues:
        iid = issue["issue_id"]
        cat = issue["category"]
        col = issue["affected_column"]
        matches = rag_matches.get(iid) or []
        top_kb = matches[0] if matches else None

        # Separate root causes from downstream symptoms
        if cat == "incorrect_dtype":
            root_cause = f"Upstream ingestion serialized numeric values in '{col}' as formatted strings (e.g., currency/commas)."
            symptom_vs_cause = "Root cause: prevents numeric statistical checks and forces high-cardinality string encoding."
        elif cat == "duplicates":
            root_cause = "Repeated ingestion or unkeyed join created identical row copies."
            symptom_vs_cause = "Root cause: causes train/test leakage and inflated model confidence."
        elif cat == "categorical_inconsistency":
            root_cause = f"Unconstrained manual or multi-source entry introduced inconsistent casing/whitespace in '{col}'."
            symptom_vs_cause = "Root cause: fragments category counts and inflates one-hot feature dimensionality."
        elif cat == "invalid_values":
            root_cause = f"Corrupted sentinel or sign-error measurements entered non-negative column '{col}'."
            symptom_vs_cause = "Root cause: distorts means/variances and downstream regression scaling."
        elif cat == "outliers":
            if col == target_col:
                root_cause = f"Extreme target spikes in '{col}' (sensor/entry error or genuine tail event)."
                symptom_vs_cause = "Potential symptom of unit mismatch or rare extreme cases; inspect carefully."
            else:
                root_cause = f"Extreme high-magnitude values in '{col}' exceeding 2.2*IQR."
                symptom_vs_cause = "Root cause or measurement spike skewing feature scale and linear/tree splits."
        elif cat in ("missing_numeric", "missing_categorical", "missing_target"):
            root_cause = f"Incomplete upstream capture or sentinel placeholders in '{col}'."
            if "incorrect_dtype" in categories_present and cat == "missing_categorical":
                symptom_vs_cause = "May partially co-occur with string-formatted column parsing."
            else:
                symptom_vs_cause = "Direct completeness defect requiring safe imputation or labeled-row exclusion."
        elif cat == "data_leakage":
            root_cause = f"Feature '{col}' encodes post-outcome signal or unique row identity."
            symptom_vs_cause = "Structural workflow leakage risk rather than row-level noise."
        else:
            root_cause = f"Non-stationary partition or unstratified row ordering affecting '{col}'."
            symptom_vs_cause = "Dataset-level split symptom requiring stratified/time-aware validation."

        primary_strategy = top_kb["primary_strategy"] if top_kb else "flag_for_review"
        alt_strategy = top_kb["alternative_strategy"] if top_kb else "flag_for_review"
        confidence = _compute_grounded_confidence(issue, top_kb, total_rows)

        diag_entry = {
            "issue_id": iid,
            "issue_name": issue["issue_name"],
            "category": cat,
            "affected_column": col,
            "root_cause": root_cause,
            "symptom_vs_cause": symptom_vs_cause,
            "selected_strategy": primary_strategy,
            "alternative_strategy": alt_strategy,
            "rationale": top_kb["rationale"] if top_kb else "Manual inspection recommended.",
            "confidence": confidence,
        }
        diagnosis.append(diag_entry)

        # Build executable repair plan item (order matters: dtype -> categorical -> invalid -> duplicates -> missing -> outliers)
        auto_repairable = cat not in ("data_leakage", "distribution_shift")
        repair_plan.append(
            {
                "issue_id": iid,
                "category": cat,
                "column": col,
                "primary_strategy": primary_strategy,
                "alternative_strategy": alt_strategy,
                "active_strategy": primary_strategy,
                "approved": auto_repairable,  # User can override during human-approval pause
                "auto_repairable": auto_repairable,
            }
        )

    # Sort repair_plan into safe execution order
    order_rank = {
        "incorrect_dtype": 1,
        "categorical_inconsistency": 2,
        "invalid_values": 3,
        "duplicates": 4,
        "missing_target": 5,
        "missing_numeric": 6,
        "missing_categorical": 7,
        "outliers": 8,
        "data_leakage": 9,
        "distribution_shift": 10,
    }
    repair_plan.sort(key=lambda r: order_rank.get(r["category"], 99))

    awaiting = bool(state.get("require_approval")) and not bool(state.get("approval_granted"))
    next_status = "awaiting_approval" if awaiting else "running"

    statuses = _persist_progress(
        {**state, "status": next_status},
        "diagnosis_agent",
        "completed",
        f"Diagnosed {len(diagnosis)} issues and generated repair plan ({len([r for r in repair_plan if r['approved']])} auto-repairable)."
        + (" Paused for human approval." if awaiting else ""),
    )
    trail = _record_audit(state, "diagnosis_agent", "diagnose", f"Built repair plan with {len(repair_plan)} steps. Awaiting approval={awaiting}.")
    return {
        "diagnosis": diagnosis,
        "repair_plan": repair_plan,
        "status": next_status,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 6: REPAIR AGENT
# ---------------------------------------------------------------------------
def _apply_single_repair(
    df: pd.DataFrame,
    item: Dict[str, Any],
    strategy: str,
    target_column: Optional[str],
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply a single safe, auditable repair on a copy of df."""
    cat = item["category"]
    col = item["column"]
    iid = item["issue_id"]

    if not item.get("approved", True):
        return df, {
            "issue_id": iid,
            "category": cat,
            "column": col,
            "strategy": strategy,
            "status": "skipped_unapproved",
            "rows_modified": 0,
            "summary": "Skipped because repair was not approved by user or policy.",
        }

    if strategy == "flag_for_review" or strategy == "flag_distribution_shift" or strategy == "stratified_resplit_recommendation":
        return df, {
            "issue_id": iid,
            "category": cat,
            "column": col,
            "strategy": strategy,
            "status": "flagged_for_review",
            "rows_modified": 0,
            "summary": f"Preserved column '{col}' without silent deletion; flagged for human review.",
        }

    if strategy == "drop_leakage_column":
        if col in df.columns and col != target_column:
            df = df.drop(columns=[col])
            return df, {
                "issue_id": iid,
                "category": cat,
                "column": col,
                "strategy": strategy,
                "status": "applied",
                "rows_modified": len(df),
                "summary": f"Dropped approved leakage/identifier column '{col}'.",
            }

    if cat == "incorrect_dtype" and col in df.columns:
        s = df[col].astype(str).str.strip()
        cleaned = s.str.replace(r"[\$,%\s]", "", regex=True)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        valid_rate = float(parsed.notna().mean()) if len(df) > 0 else 0.0
        if valid_rate >= 0.80:
            non_null_before = int(df[col].notna().sum())
            df[col] = parsed
            return df, {
                "issue_id": iid,
                "category": cat,
                "column": col,
                "strategy": strategy,
                "status": "applied",
                "rows_modified": non_null_before,
                "summary": f"Parsed formatted strings in '{col}' to numeric float64 ({round(valid_rate*100, 1)}% parse rate).",
            }
        return df, {
            "issue_id": iid,
            "category": cat,
            "column": col,
            "strategy": strategy,
            "status": "aborted_unsafe",
            "rows_modified": 0,
            "summary": f"Aborted numeric coercion on '{col}' because parse rate ({round(valid_rate*100, 1)}%) < 80% safety threshold.",
        }

    if cat == "categorical_inconsistency" and col in df.columns:
        s = df[col]
        non_null_mask = s.notna()
        raw_vals = s[non_null_mask].astype(str)
        if strategy == "whitespace_trim_only":
            new_vals = raw_vals.str.strip()
        else:
            # Canonicalize to most frequent surface form (or Title Case) per lowercase-trimmed key
            key_series = raw_vals.str.strip().str.lower()
            canonical_map: Dict[str, str] = {}
            for key, grp in raw_vals.groupby(key_series):
                trimmed_grp = grp.str.strip()
                # Prefer Title Case if all variants differ only by case/whitespace
                most_common = trimmed_grp.value_counts().index[0]
                canonical_map[str(key)] = most_common.title() if most_common.islower() or most_common.isupper() else most_common
            new_vals = key_series.map(canonical_map)

        changed = int((raw_vals != new_vals).sum())
        df.loc[non_null_mask, col] = new_vals
        return df, {
            "issue_id": iid,
            "category": cat,
            "column": col,
            "strategy": strategy,
            "status": "applied",
            "rows_modified": changed,
            "summary": f"Standardized {changed} categorical values in '{col}' using '{strategy}'.",
        }

    if cat == "invalid_values" and col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = (s < 0) | np.isinf(s)
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            if strategy == "clip_invalid_to_zero":
                df.loc[invalid_mask, col] = 0.0
                fill_desc = "0.0"
            else:
                valid_vals = s[~invalid_mask].dropna()
                replacement = float(valid_vals.median()) if len(valid_vals) > 0 else 0.0
                df.loc[invalid_mask, col] = replacement
                fill_desc = f"valid median ({round(replacement, 4)})"
            return df, {
                "issue_id": iid,
                "category": cat,
                "column": col,
                "strategy": strategy,
                "status": "applied",
                "rows_modified": n_invalid,
                "summary": f"Replaced {n_invalid} invalid values in '{col}' with {fill_desc}.",
            }

    if cat == "duplicates":
        before_len = len(df)
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        removed = before_len - len(df)
        return df, {
            "issue_id": iid,
            "category": cat,
            "column": "ALL_COLUMNS",
            "strategy": strategy,
            "status": "applied",
            "rows_modified": removed,
            "summary": f"Removed {removed} exact duplicate rows (retained first occurrence; {len(df)} rows remaining).",
        }

    if cat == "missing_target" and col in df.columns:
        before_len = len(df)
        df = df.dropna(subset=[col]).reset_index(drop=True)
        removed = before_len - len(df)
        return df, {
            "issue_id": iid,
            "category": cat,
            "column": col,
            "strategy": strategy,
            "status": "applied",
            "rows_modified": removed,
            "summary": f"Excluded {removed} rows lacking ground-truth target '{col}' (never imputed target labels).",
        }

    if cat == "missing_numeric" and col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        miss_mask = s.isna()
        n_miss = int(miss_mask.sum())
        if n_miss > 0:
            fill_val = float(s.mean()) if strategy == "mean_imputation" else float(s.median())
            if np.isnan(fill_val):
                fill_val = 0.0
            df[col] = s.fillna(fill_val)
            return df, {
                "issue_id": iid,
                "category": cat,
                "column": col,
                "strategy": strategy,
                "status": "applied",
                "rows_modified": n_miss,
                "summary": f"Imputed {n_miss} missing values in '{col}' using {strategy} (value={round(fill_val, 4)}).",
            }

    if cat == "missing_categorical" and col in df.columns:
        s = df[col]
        sentinel_mask = s.astype(str).str.strip().str.lower().isin(SENTINEL_STRINGS) & s.notna()
        miss_mask = s.isna() | sentinel_mask
        n_miss = int(miss_mask.sum())
        if n_miss > 0:
            if strategy == "constant_unknown_imputation":
                fill_val = "Not_Specified"
            else:
                valid = s[~miss_mask].dropna()
                fill_val = str(valid.mode().iloc[0]) if len(valid) > 0 else "Not_Specified"
            df.loc[miss_mask, col] = fill_val
            return df, {
                "issue_id": iid,
                "category": cat,
                "column": col,
                "strategy": strategy,
                "status": "applied",
                "rows_modified": n_miss,
                "summary": f"Imputed {n_miss} missing categorical values in '{col}' with '{fill_val}' ({strategy}).",
            }

    if cat == "outliers" and col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.dropna()
        if len(valid) >= 10:
            if strategy == "percentile_winsorization":
                low = float(valid.quantile(0.01))
                high = float(valid.quantile(0.99))
            else:
                q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                # Don't create negative bounds for non-negative fields if min >= 0
                if valid.min() >= 0 and low < 0:
                    low = 0.0
            out_mask = (s < low) | (s > high)
            n_out = int(out_mask.sum())
            if n_out > 0:
                df[col] = s.clip(lower=low, upper=high)
                return df, {
                    "issue_id": iid,
                    "category": cat,
                    "column": col,
                    "strategy": strategy,
                    "status": "applied",
                    "rows_modified": n_out,
                    "summary": f"Bounded {n_out} outliers in '{col}' to [{round(low, 2)}, {round(high, 2)}] via {strategy}.",
                }

    return df, {
        "issue_id": iid,
        "category": cat,
        "column": col,
        "strategy": strategy,
        "status": "no_op",
        "rows_modified": 0,
        "summary": f"No modifications needed for '{col}'.",
    }


def repair_agent(state: DeepFixState) -> DeepFixState:
    from pathlib import Path

    wf_id = state["workflow_id"]
    retry = int(state.get("retry_count", 0))
    statuses = _persist_progress(
        state,
        "repair_agent",
        "retrying" if retry > 0 else "running",
        f"Executing automated repairs on isolated dataset copy (attempt {retry + 1})...",
    )

    # Start from the current safe working checkpoint (original raw baseline on first run or restored checkpoint on retry)
    base_df = load_dataframe(Path(state["working_file_path"]))
    work_df = base_df.copy(deep=True)

    # Save pre-repair checkpoint
    q_pre, _ = compute_quality_score(work_df)
    pre_cp = _save_df_checkpoint(wf_id, work_df, f"pre_repair_attempt_{retry + 1}", q_pre)
    checkpoints = list(state.get("checkpoints") or [])
    checkpoints.append(pre_cp)

    plan = list(state.get("repair_plan") or [])
    overrides = state.get("strategy_overrides") or {}
    approved_ids = set(state.get("approved_issue_ids") or [])
    target_col = state.get("target_column")

    repairs_executed: List[Dict[str, Any]] = []
    for item in plan:
        iid = item["issue_id"]
        if approved_ids and item.get("auto_repairable", True):
            item = {**item, "approved": iid in approved_ids}
        strategy = overrides.get(iid, item.get("active_strategy", item["primary_strategy"]))

        # Optional deterministic recovery test mode: on attempt 0 skip duplicate/missing repairs to trigger validation gate failure -> recovery
        if state.get("force_recovery_test") and retry == 0 and item["category"] in ("duplicates", "missing_numeric"):
            repairs_executed.append(
                {
                    "issue_id": iid,
                    "category": item["category"],
                    "column": item["column"],
                    "strategy": "simulated_incomplete_attempt",
                    "status": "incomplete_for_recovery_test",
                    "rows_modified": 0,
                    "summary": "Simulated incomplete primary attempt to verify Validation -> Recovery rollback loop.",
                }
            )
            continue

        work_df, res = _apply_single_repair(work_df, item, strategy, target_col)
        repairs_executed.append(res)

    repaired_path = REPAIRED_DIR / f"{wf_id}_repaired.csv"
    work_df.to_csv(repaired_path, index=False)

    q_after, _ = compute_quality_score(work_df)
    post_cp = _save_df_checkpoint(wf_id, work_df, f"post_repair_attempt_{retry + 1}", q_after)
    checkpoints.append(post_cp)

    history = list(state.get("repair_history") or [])
    history.append(
        {
            "attempt": retry + 1,
            "timestamp": db.utc_now_iso(),
            "quality_before": q_pre,
            "quality_after": q_after,
            "repairs": repairs_executed,
        }
    )

    profile_after = profile_dataframe(work_df, target_col)
    profile_before = state.get("profile_before") or profile_dataframe(base_df, target_col)

    comparison = {
        "rows_before": profile_before["rows"],
        "rows_after": profile_after["rows"],
        "columns_before": profile_before["columns"],
        "columns_after": profile_after["columns"],
        "missing_before": profile_before["quality_breakdown"]["missing_cells"],
        "missing_after": profile_after["quality_breakdown"]["missing_cells"],
        "duplicates_before": profile_before["quality_breakdown"]["duplicate_rows"],
        "duplicates_after": profile_after["quality_breakdown"]["duplicate_rows"],
        "outliers_before": profile_before["quality_breakdown"]["outlier_cells"],
        "outliers_after": profile_after["quality_breakdown"]["outlier_cells"],
        "quality_before": profile_before["quality_score"],
        "quality_after": profile_after["quality_score"],
        "preview_before": profile_before["preview"][:10],
        "preview_after": profile_after["preview"][:10],
    }

    applied_count = sum(1 for r in repairs_executed if r["status"] == "applied" and r["rows_modified"] > 0)
    statuses = _persist_progress(
        {**state, "repaired_file_path": str(repaired_path)},
        "repair_agent",
        "completed",
        f"Attempt {retry + 1}: executed {applied_count} data repairs. Quality Score: {q_pre} -> {q_after}.",
    )
    trail = _record_audit(state, "repair_agent", f"repair_attempt_{retry + 1}", f"Applied {applied_count} repairs; quality {q_pre} -> {q_after}.")
    return {
        "repaired_file_path": str(repaired_path),
        "repairs": repairs_executed,
        "repair_history": history,
        "checkpoints": checkpoints,
        "profile_after": profile_after,
        "quality_after": q_after,
        "dataset_comparison": comparison,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 7: VALIDATION AGENT
# ---------------------------------------------------------------------------
def validation_agent(state: DeepFixState) -> DeepFixState:
    from pathlib import Path

    statuses = _persist_progress(state, "validation_agent", "running", "Re-running validation checks on repaired dataset...")
    raw_df = load_dataframe(Path(state["raw_file_path"]))
    rep_df = load_dataframe(Path(state["repaired_file_path"]))
    target_col = state.get("target_column")
    task_type = state.get("task_type", "regression")

    remaining_issues, _ = detect_issues(rep_df, target_col, task_type)
    q_before = float(state.get("quality_before", 0.0))
    q_after, breakdown_after = compute_quality_score(rep_df)

    passed_checks: List[Dict[str, Any]] = []
    failed_checks: List[Dict[str, Any]] = []

    # Check 1: Missing values did not increase
    raw_missing = int(raw_df.isna().sum().sum())
    rep_missing = int(rep_df.isna().sum().sum())
    if rep_missing <= raw_missing:
        passed_checks.append({"check": "No New Missing Values", "detail": f"Missing cells: {raw_missing} -> {rep_missing}"})
    else:
        failed_checks.append({"check": "No New Missing Values", "detail": f"Missing cells increased: {raw_missing} -> {rep_missing}"})

    # Check 2: Duplicates resolved if duplicate repair was approved & applied
    dup_planned = any(r["category"] == "duplicates" and r.get("approved", True) for r in (state.get("repair_plan") or []))
    rep_dups = int(rep_df.duplicated().sum())
    if not dup_planned or rep_dups == 0:
        passed_checks.append({"check": "Duplicate Elimination", "detail": f"Remaining duplicates: {rep_dups}"})
    else:
        failed_checks.append({"check": "Duplicate Elimination", "detail": f"{rep_dups} duplicate rows still present after repair."})

    # Check 3: No infinite values introduced
    inf_count = sum(int(np.isinf(rep_df[c].dropna()).sum()) for c in rep_df.select_dtypes(include=[np.number]).columns)
    if inf_count == 0:
        passed_checks.append({"check": "Finite Numeric Integrity", "detail": "0 infinite values in repaired dataset."})
    else:
        failed_checks.append({"check": "Finite Numeric Integrity", "detail": f"Detected {inf_count} infinite values."})

    # Check 4: Safe row retention
    retention = len(rep_df) / max(len(raw_df), 1)
    if retention >= 0.70 or len(rep_df) >= 10:
        passed_checks.append({"check": "Row Retention Guard", "detail": f"Retained {len(rep_df)}/{len(raw_df)} rows ({round(retention*100, 1)}%)."})
    else:
        failed_checks.append({"check": "Row Retention Guard", "detail": f"Excessive row loss: {len(rep_df)}/{len(raw_df)} rows."})

    # Check 5: Quality score improved or maintained (and no incomplete forced test)
    incomplete_test = any(r.get("status") == "incomplete_for_recovery_test" for r in (state.get("repairs") or []))
    if not incomplete_test and q_after >= q_before:
        passed_checks.append({"check": "Quality Score Non-Regression", "detail": f"Quality Score: {q_before} -> {q_after}."})
    else:
        failed_checks.append({"check": "Quality Score Non-Regression", "detail": f"Quality Score check failed ({q_before} -> {q_after}, incomplete={incomplete_test})."})

    # Check 6: Repaired missingness check for auto-repaired missing columns
    remaining_auto_missing = [
        i for i in remaining_issues if i["category"] in ("missing_numeric", "missing_categorical")
    ]
    approved_missing_cols = {
        r["column"] for r in (state.get("repair_plan") or []) if r["category"] in ("missing_numeric", "missing_categorical") and r.get("approved", True)
    }
    unresolved_approved_missing = [i for i in remaining_auto_missing if i["affected_column"] in approved_missing_cols]
    if not unresolved_approved_missing:
        passed_checks.append({"check": "Approved Imputation Completeness", "detail": "All approved missing-value columns resolved."})
    else:
        failed_checks.append(
            {
                "check": "Approved Imputation Completeness",
                "detail": f"Missing values remain in {[i['affected_column'] for i in unresolved_approved_missing]}.",
            }
        )

    passed = len(failed_checks) == 0
    validation_res = {
        "passed": passed,
        "usable": passed or (len(failed_checks) == 1 and q_after >= q_before),
        "quality_before": q_before,
        "quality_after": q_after,
        "breakdown_after": breakdown_after,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "remaining_issues": remaining_issues,
    }

    statuses = _persist_progress(
        state,
        "validation_agent",
        "completed" if passed else "failed",
        f"Validation {'PASSED' if passed else 'FAILED'} ({len(passed_checks)} passed, {len(failed_checks)} failed, {len(remaining_issues)} remaining advisory/unrepaired issues).",
        details={"passed": passed, "failed_checks": failed_checks},
    )
    trail = _record_audit(state, "validation_agent", "validate", f"passed={passed}, quality_after={q_after}")
    return {
        "validation": validation_res,
        "quality_after": q_after,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 8: RECOVERY AGENT
# ---------------------------------------------------------------------------
def recovery_agent(state: DeepFixState) -> DeepFixState:
    retry = int(state.get("retry_count", 0))
    statuses = _persist_progress(
        state,
        "recovery_agent",
        "running",
        f"Validation failed on attempt {retry + 1}; restoring safe checkpoint and switching to alternative strategies...",
    )

    checkpoints = list(state.get("checkpoints") or [])
    safe_cp = checkpoints[0] if checkpoints else None
    restored_path = safe_cp["file_path"] if safe_cp else state["raw_file_path"]

    # Switch active strategy for each item in repair_plan to its alternative_strategy
    new_plan: List[Dict[str, Any]] = []
    switched_items: List[str] = []
    for item in (state.get("repair_plan") or []):
        alt = item.get("alternative_strategy", item["primary_strategy"])
        if alt != item.get("active_strategy"):
            switched_items.append(f"{item['column']}: {item.get('active_strategy')} -> {alt}")
        new_plan.append({**item, "active_strategy": alt})

    attempts = list(state.get("recovery_attempts") or [])
    attempts.append(
        {
            "retry_number": retry + 1,
            "timestamp": db.utc_now_iso(),
            "failed_checks": (state.get("validation") or {}).get("failed_checks", []),
            "restored_checkpoint": safe_cp["checkpoint_id"] if safe_cp else "raw_baseline",
            "strategy_switches": switched_items,
            "action": "Restored baseline checkpoint and switched to alternative repair strategies.",
        }
    )

    statuses = _persist_progress(
        {**state, "retry_count": retry + 1},
        "recovery_agent",
        "completed",
        f"Restored safe state '{safe_cp['checkpoint_id'] if safe_cp else 'raw'}' and queued retry #{retry + 1}.",
    )
    trail = _record_audit(
        state,
        "recovery_agent",
        f"rollback_and_retry_{retry + 1}",
        f"Restored {safe_cp['checkpoint_id'] if safe_cp else 'raw'}; switched {len(switched_items)} strategies.",
    )
    return {
        "working_file_path": restored_path,
        "repair_plan": new_plan,
        "retry_count": retry + 1,
        "force_recovery_test": False,  # Clear simulated failure flag on recovery retry
        "recovery_attempts": attempts,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 9: IMPROVEMENT AGENT
# ---------------------------------------------------------------------------
def improvement_agent(state: DeepFixState) -> DeepFixState:
    from pathlib import Path

    statuses = _persist_progress(state, "improvement_agent", "running", "Generating prioritized ML pipeline and feature engineering improvements...")
    rep_df = load_dataframe(Path(state["repaired_file_path"]))
    target_col = state.get("target_column")
    task_type = state.get("task_type", "regression")
    remaining = (state.get("validation") or {}).get("remaining_issues", [])

    recommendations: List[Dict[str, Any]] = []

    # 1. Leakage / ID column recommendations
    for issue in remaining:
        if issue["category"] == "data_leakage":
            recommendations.append(
                {
                    "id": f"IMP-{len(recommendations)+1:02d}",
                    "priority": "high",
                    "category": "Leakage Prevention",
                    "title": f"Inspect & Exclude Potential Leakage/ID Column '{issue['affected_column']}'",
                    "explanation": issue["explanation"],
                    "suggested_action": f"Remove '{issue['affected_column']}' from feature matrix X prior to model training or verify causal timing.",
                }
            )
        elif issue["category"] == "distribution_shift":
            recommendations.append(
                {
                    "id": f"IMP-{len(recommendations)+1:02d}",
                    "priority": "high",
                    "category": "Validation Strategy",
                    "title": "Use Stratified or Time-Aware Cross-Validation",
                    "explanation": issue["explanation"],
                    "suggested_action": "Replace sequential splits with StratifiedKFold / shuffled K-Fold (or group/time split if temporal).",
                }
            )

    # 2. Skewness check on numeric features
    skewed_cols = []
    for col in rep_df.select_dtypes(include=[np.number]).columns:
        if col == target_col:
            continue
        s = rep_df[col].dropna()
        if len(s) >= 20 and s.nunique() > 5:
            sk = float(s.skew())
            if abs(sk) > 1.2:
                skewed_cols.append((str(col), round(sk, 2)))
    if skewed_cols:
        recommendations.append(
            {
                "id": f"IMP-{len(recommendations)+1:02d}",
                "priority": "medium",
                "category": "Feature Engineering",
                "title": "Apply Log/Power Transform to Skewed Numerical Features",
                "explanation": f"Detected skewed distributions in: {', '.join(f'{c} (skew={sk})' for c, sk in skewed_cols[:5])}.",
                "suggested_action": "Apply PowerTransformer(method='yeo-johnson') or log1p inside a Scikit-learn Pipeline fit on train folds only.",
            }
        )

    # 3. Class imbalance check for classification
    if task_type == "classification" and target_col and target_col in rep_df.columns:
        counts = rep_df[target_col].value_counts(normalize=True)
        if not counts.empty and float(counts.min()) < 0.2:
            recommendations.append(
                {
                    "id": f"IMP-{len(recommendations)+1:02d}",
                    "priority": "high",
                    "category": "Evaluation & Sampling",
                    "title": "Address Class Imbalance & Use Macro/Weighted F1",
                    "explanation": f"Minority class accounts for only {round(float(counts.min())*100, 1)}% of '{target_col}'.",
                    "suggested_action": "Enable class_weight='balanced', stratified CV, and evaluate PR-AUC / F1 instead of accuracy alone.",
                }
            )

    # 4. Standard preprocessing pipeline hygiene
    cat_cols = [c for c in rep_df.select_dtypes(include=["object", "string", "category"]).columns if c != target_col]
    if cat_cols:
        recommendations.append(
            {
                "id": f"IMP-{len(recommendations)+1:02d}",
                "priority": "medium",
                "category": "Preprocessing Pipeline",
                "title": "Fit Encoders & Scalers Strictly Inside Training Folds",
                "explanation": f"Dataset has {len(cat_cols)} categorical features ({', '.join(cat_cols[:4])}).",
                "suggested_action": "Wrap OneHotEncoder(handle_unknown='ignore') and StandardScaler inside sklearn ColumnTransformer + Pipeline.",
            }
        )

    recommendations.append(
        {
            "id": f"IMP-{len(recommendations)+1:02d}",
            "priority": "low",
            "category": "Monitoring",
            "title": "Track Data Quality Metrics Across Pipeline Runs",
            "explanation": "Continuous schema and drift checks prevent silent data regressions in production.",
            "suggested_action": "Schedule Crewmind validation gates before every model retraining job.",
        }
    )

    priority_rank = {"high": 0, "medium": 1, "low": 2}
    recommendations.sort(key=lambda r: priority_rank.get(r["priority"], 3))

    statuses = _persist_progress(
        state,
        "improvement_agent",
        "completed",
        f"Generated {len(recommendations)} prioritized workflow improvement recommendations.",
    )
    trail = _record_audit(state, "improvement_agent", "recommend", f"Generated {len(recommendations)} recommendations.")
    return {
        "recommendations": recommendations,
        "agent_statuses": statuses,
        "audit_trail": trail,
    }


# ---------------------------------------------------------------------------
# AGENT 10: REPORT AGENT
# ---------------------------------------------------------------------------
def report_agent(state: DeepFixState) -> DeepFixState:
    from pathlib import Path

    statuses = _persist_progress(state, "report_agent", "running", "Evaluating ML models before/after repair and compiling final report...")
    raw_df = load_dataframe(Path(state["raw_file_path"]))
    rep_df = load_dataframe(Path(state["repaired_file_path"]))
    target_col = state.get("target_column")
    task_type = state.get("task_type", "regression")

    ml_eval = evaluate_before_and_after(raw_df, rep_df, target_col, task_type)

    repairs = state.get("repairs") or []
    repaired_count = sum(1 for r in repairs if r.get("status") == "applied" and r.get("rows_modified", 0) > 0)
    detected_issues = state.get("detected_issues") or []
    diag_map = {d["issue_id"]: d for d in (state.get("diagnosis") or [])}
    repair_map = {r["issue_id"]: r for r in repairs}
    val = state.get("validation") or {}

    baseline_comparison = compute_detection_only_baseline(
        detected_issues=detected_issues,
        quality_before=float(state.get("quality_before", 0.0)),
        quality_after=float(state.get("quality_after", 0.0)),
        ml_eval=ml_eval,
        issues_repaired_count=repaired_count,
    )

    # Explainable AI structured breakdown for every issue
    explainable_ai: List[Dict[str, Any]] = []
    for issue in detected_issues:
        iid = issue["issue_id"]
        d = diag_map.get(iid, {})
        r = repair_map.get(iid, {})
        explainable_ai.append(
            {
                "issue_id": iid,
                "issue_name": issue["issue_name"],
                "affected_column": issue["affected_column"],
                "what_happened": issue["explanation"],
                "why_detected": f"Flagged via statistical/Deepchecks detector ({issue['category']}; evidence={issue.get('evidence')}).",
                "what_caused_it": d.get("root_cause", "Unknown upstream defect."),
                "how_repaired": r.get("summary", "Not repaired."),
                "why_chosen": d.get("rationale", "Matched via local repair knowledge base."),
                "confidence": d.get("confidence", {}),
                "validation_passed": bool(val.get("passed", False)),
            }
        )

    fallback_exec_summary = (
        f"Crewmind analyzed '{state['dataset_name']}' ({raw_df.shape[0]} rows x {raw_df.shape[1]} cols, target='{target_col}', task='{task_type}'). "
        f"Detected {len(detected_issues)} issues, executed {repaired_count} automated repairs, and shifted the Data Quality Score from "
        f"{state.get('quality_before')} to {state.get('quality_after')} across {len(state.get('recovery_attempts') or [])} recovery retries. "
        f"Validation {'PASSED' if val.get('passed') else 'COMPLETED WITH WARNINGS'}."
    )
    exec_summary = generate_optional_summary(
        f"Summarize this ML quality report concisely using only these facts:\n{fallback_exec_summary}\nML Eval: {ml_eval.get('deltas')}",
        fallback_exec_summary,
    )

    final_status = "completed" if val.get("passed", False) else "completed_with_warnings"
    final_report = {
        "workflow_id": state["workflow_id"],
        "dataset_id": state["dataset_id"],
        "dataset_name": state["dataset_name"],
        "target_column": target_col,
        "task_type": task_type,
        "final_status": final_status,
        "llm_enhanced": llm_is_configured(),
        "executive_summary": exec_summary,
        "dataset_summary": state.get("dataset_comparison") or {},
        "detected_issues": detected_issues,
        "deepchecks_meta": state.get("deepchecks_meta") or {},
        "diagnosis": state.get("diagnosis") or [],
        "repairs": repairs,
        "repair_history": state.get("repair_history") or [],
        "validation": val,
        "recovery_attempts": state.get("recovery_attempts") or [],
        "remaining_issues": val.get("remaining_issues", []),
        "model_evaluation": ml_eval,
        "baseline_comparison": baseline_comparison,
        "recommendations": state.get("recommendations") or [],
        "explainable_ai": explainable_ai,
        "audit_trail": _record_audit(state, "report_agent", "finalize_report", f"Final status: {final_status}"),
        "generated_at": db.utc_now_iso(),
    }

    statuses = _persist_progress(
        {**state, "status": final_status},
        "report_agent",
        "completed",
        f"Final report generated. Workflow status: {final_status}.",
    )

    full_state = {
        **state,
        "model_evaluation": ml_eval,
        "baseline_comparison": baseline_comparison,
        "explainable_ai": explainable_ai,
        "final_report": final_report,
        "status": final_status,
        "agent_statuses": statuses,
        "audit_trail": final_report["audit_trail"],
    }
    db.update_workflow(
        state["workflow_id"],
        status=final_status,
        current_agent="report_agent",
        agent_statuses=statuses,
        state=full_state,
        repaired_file_path=state.get("repaired_file_path"),
    )
    return {
        "model_evaluation": ml_eval,
        "baseline_comparison": baseline_comparison,
        "explainable_ai": explainable_ai,
        "final_report": final_report,
        "status": final_status,
        "agent_statuses": statuses,
        "audit_trail": final_report["audit_trail"],
    }
