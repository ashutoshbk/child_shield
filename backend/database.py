"""SQLite job & SHA-256 result cache store."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional


class JobDatabase:
    """Thread-safe SQLite store for video analysis jobs and cached results."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    video_hash TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    feed_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    stage_label TEXT NOT NULL DEFAULT 'Queued',
                    error TEXT,
                    result_path TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_hash ON jobs(video_hash)"
            )

    def create_job(
        self,
        job_id: str,
        video_hash: str,
        filename: str,
        video_path: str,
        feed_id: str,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, video_hash, filename, video_path, feed_id,
                    status, progress, stage_label, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'QUEUED', 0, 'Queued', ?, ?)
                """,
                (job_id, video_hash, filename, video_path, feed_id, now, now),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        stage_label: Optional[str] = None,
        error: Optional[str] = None,
        result_path: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [time.time()]
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if progress is not None:
            fields.append("progress = ?")
            values.append(progress)
        if stage_label is not None:
            fields.append("stage_label = ?")
            values.append(stage_label)
        if error is not None:
            fields.append("error = ?")
            values.append(error)
        if result_path is not None:
            fields.append("result_path = ?")
            values.append(result_path)
        values.append(job_id)

        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?",
                values,
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def find_cached_job(self, video_hash: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE video_hash = ? AND status = 'COMPLETED' AND result_path IS NOT NULL
                ORDER BY created_at DESC LIMIT 1
                """,
                (video_hash,),
            ).fetchone()
        if not row:
            return None
        job = dict(row)
        if job.get("result_path") and Path(job["result_path"]).exists():
            return job
        return None

    def load_result(self, job_id: str) -> Optional[dict[str, Any]]:
        job = self.get_job(job_id)
        if not job or not job.get("result_path"):
            return None
        path = Path(job["result_path"])
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def count_jobs_using_video(self, video_path: str, exclude_job_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE video_path = ? AND id != ?",
                (video_path, exclude_job_id),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0
