"""SQLite persistence layer for datasets, workflows, agent logs, checkpoints, and history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from app.config import DB_PATH, ensure_directories


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    ensure_directories()
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0,
                rows INTEGER NOT NULL,
                columns INTEGER NOT NULL,
                profile_json TEXT NOT NULL,
                injected_manifest_json TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workflows (
                workflow_id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                target_column TEXT,
                task_type TEXT,
                status TEXT NOT NULL,
                current_agent TEXT,
                require_approval INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 2,
                agent_statuses_json TEXT NOT NULL,
                state_json TEXT NOT NULL,
                repaired_file_path TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error TEXT,
                FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
            );

            CREATE TABLE IF NOT EXISTS agent_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                details_json TEXT,
                timestamp TEXT NOT NULL,
                FOREIGN KEY(workflow_id) REFERENCES workflows(workflow_id)
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                workflow_id TEXT NOT NULL,
                label TEXT NOT NULL,
                file_path TEXT NOT NULL,
                quality_score REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(workflow_id) REFERENCES workflows(workflow_id)
            );
            """
        )


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    ensure_directories()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def save_dataset(
    dataset_id: str,
    filename: str,
    file_path: str,
    is_demo: bool,
    rows: int,
    columns: int,
    profile: Dict[str, Any],
    injected_manifest: Optional[List[Dict[str, Any]]] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO datasets
            (dataset_id, filename, file_path, is_demo, rows, columns, profile_json, injected_manifest_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                filename,
                file_path,
                1 if is_demo else 0,
                rows,
                columns,
                json.dumps(profile, default=str),
                json.dumps(injected_manifest, default=str) if injected_manifest is not None else None,
                utc_now_iso(),
            ),
        )


def get_dataset(dataset_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_demo"] = bool(d["is_demo"])
        d["profile"] = json.loads(d.pop("profile_json"))
        manifest_raw = d.pop("injected_manifest_json")
        d["injected_manifest"] = json.loads(manifest_raw) if manifest_raw else None
        return d


def list_datasets() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        res = []
        for row in rows:
            d = dict(row)
            d["is_demo"] = bool(d["is_demo"])
            d["profile"] = json.loads(d.pop("profile_json"))
            manifest_raw = d.pop("injected_manifest_json")
            d["injected_manifest"] = json.loads(manifest_raw) if manifest_raw else None
            res.append(d)
        return res


def create_workflow(
    workflow_id: str,
    dataset_id: str,
    dataset_name: str,
    target_column: Optional[str],
    task_type: Optional[str],
    require_approval: bool,
    max_retries: int,
    agent_statuses: Dict[str, str],
    initial_state: Dict[str, Any],
) -> None:
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO workflows
            (workflow_id, dataset_id, dataset_name, target_column, task_type, status, current_agent,
             require_approval, retry_count, max_retries, agent_statuses_json, state_json, repaired_file_path,
             created_at, updated_at, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workflow_id,
                dataset_id,
                dataset_name,
                target_column,
                task_type,
                "pending",
                "manager_agent",
                1 if require_approval else 0,
                0,
                max_retries,
                json.dumps(agent_statuses),
                json.dumps(initial_state, default=str),
                None,
                now,
                now,
                None,
            ),
        )


def update_workflow(
    workflow_id: str,
    *,
    status: Optional[str] = None,
    current_agent: Optional[str] = None,
    target_column: Optional[str] = None,
    task_type: Optional[str] = None,
    retry_count: Optional[int] = None,
    agent_statuses: Optional[Dict[str, str]] = None,
    state: Optional[Dict[str, Any]] = None,
    repaired_file_path: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    fields = ["updated_at = ?"]
    values: List[Any] = [utc_now_iso()]

    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if current_agent is not None:
        fields.append("current_agent = ?")
        values.append(current_agent)
    if target_column is not None:
        fields.append("target_column = ?")
        values.append(target_column)
    if task_type is not None:
        fields.append("task_type = ?")
        values.append(task_type)
    if retry_count is not None:
        fields.append("retry_count = ?")
        values.append(retry_count)
    if agent_statuses is not None:
        fields.append("agent_statuses_json = ?")
        values.append(json.dumps(agent_statuses))
    if state is not None:
        fields.append("state_json = ?")
        values.append(json.dumps(state, default=str))
    if repaired_file_path is not None:
        fields.append("repaired_file_path = ?")
        values.append(repaired_file_path)
    if error is not None:
        fields.append("error = ?")
        values.append(error)

    values.append(workflow_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE workflows SET {', '.join(fields)} WHERE workflow_id = ?", values)


def get_workflow(workflow_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM workflows WHERE workflow_id = ?", (workflow_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["require_approval"] = bool(d["require_approval"])
        d["agent_statuses"] = json.loads(d.pop("agent_statuses_json"))
        d["state"] = json.loads(d.pop("state_json"))
        return d


def list_workflows() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM workflows ORDER BY created_at DESC").fetchall()
        res = []
        for row in rows:
            d = dict(row)
            d["require_approval"] = bool(d["require_approval"])
            d["agent_statuses"] = json.loads(d.pop("agent_statuses_json"))
            d["state"] = json.loads(d.pop("state_json"))
            res.append(d)
        return res


def append_agent_log(
    workflow_id: str,
    agent_name: str,
    message: str,
    level: str = "INFO",
    details: Optional[Dict[str, Any]] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO agent_logs (workflow_id, agent_name, level, message, details_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                workflow_id,
                agent_name,
                level,
                message,
                json.dumps(details, default=str) if details else None,
                utc_now_iso(),
            ),
        )


def get_agent_logs(workflow_id: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_logs WHERE workflow_id = ? ORDER BY id ASC", (workflow_id,)
        ).fetchall()
        res = []
        for row in rows:
            d = dict(row)
            details_raw = d.pop("details_json")
            d["details"] = json.loads(details_raw) if details_raw else None
            res.append(d)
        return res


def save_checkpoint(
    checkpoint_id: str,
    workflow_id: str,
    label: str,
    file_path: str,
    quality_score: Optional[float] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO checkpoints (checkpoint_id, workflow_id, label, file_path, quality_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (checkpoint_id, workflow_id, label, file_path, quality_score, utc_now_iso()),
        )


def list_checkpoints(workflow_id: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM checkpoints WHERE workflow_id = ? ORDER BY created_at ASC", (workflow_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_checkpoint(checkpoint_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return dict(row) if row else None
