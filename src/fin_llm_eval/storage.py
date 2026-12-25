"""SQLite checkpoint store for resumable, crash-safe evaluation runs."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from fin_llm_eval.schema import FailureMode, TaskGrade


class EvalStore:
    """Lightweight SQLite persistence for per-trial evaluation checkpoints."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_results (
                run_id TEXT NOT NULL,
                provider_name TEXT NOT NULL,
                task_id TEXT NOT NULL,
                trial INTEGER NOT NULL,
                raw_output TEXT NOT NULL,
                grade_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (run_id, provider_name, task_id, trial)
            )
            """
        )
        self._conn.commit()

    def save_result(
        self,
        *,
        run_id: str,
        provider_name: str,
        task_id: str,
        trial: int,
        raw_output: str,
        grade: TaskGrade,
    ) -> bool:
        """Persist a single graded trial idempotently; skip transient provider errors."""
        if grade.failure_mode == FailureMode.PROVIDER_ERROR:
            return False

        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        self._conn.execute(
            """
            INSERT INTO eval_results (
                run_id, provider_name, task_id, trial, raw_output, grade_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, provider_name, task_id, trial) DO UPDATE SET
                raw_output = excluded.raw_output,
                grade_json = excluded.grade_json,
                created_at = excluded.created_at
            """,
            (run_id, provider_name, task_id, trial, raw_output, grade.model_dump_json(), now_iso),
        )
        self._conn.commit()
        return True

    def load_results(self, run_id: str, provider_name: str) -> dict[tuple[str, int], TaskGrade]:
        """Load cached grades for a (run_id, provider_name), ignoring any provider errors."""
        cur = self._conn.execute(
            """
            SELECT task_id, trial, grade_json
            FROM eval_results
            WHERE run_id = ? AND provider_name = ?
            """,
            (run_id, provider_name),
        )
        loaded: dict[tuple[str, int], TaskGrade] = {}
        for task_id, trial, grade_json in cur.fetchall():
            grade = TaskGrade.model_validate_json(str(grade_json))
            if grade.failure_mode == FailureMode.PROVIDER_ERROR:
                continue
            loaded[(str(task_id), int(trial))] = grade
        return loaded

    def list_runs(self) -> list[str]:
        """List distinct run identifiers stored in the database."""
        cur = self._conn.execute("SELECT DISTINCT run_id FROM eval_results ORDER BY run_id")
        return [str(row[0]) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> EvalStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
