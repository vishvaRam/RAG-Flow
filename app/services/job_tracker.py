import fcntl
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logging import logger


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class DocumentJobTracker:
    """Persists document upload/delete job state to a local JSON file."""

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.lock_path = self.file_path.with_name(self.file_path.name + ".lock")

    @contextmanager
    def _locked(self):
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    def _read_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.file_path.exists():
            return {}
        try:
            with open(self.file_path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as err:
            logger.error(f"Could not read job tracking file '{self.file_path}': {err}")
            return {}

    def _write_unlocked(self, jobs: dict[str, dict[str, Any]]) -> None:
        fd, tmp_path = tempfile.mkstemp(dir=self.file_path.parent, suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(jobs, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.file_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def create(
        self,
        operation: str,
        filename: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        job: dict[str, Any] = {
            "job_id": str(uuid.uuid4()),
            "operation": operation,
            "filename": filename,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "finished_at": None,
            "chunks_processed": None,
            "message": None,
            "error": None,
            "metadata": metadata or None,
        }
        with self._locked():
            jobs = self._read_unlocked()
            jobs[job["job_id"]] = job
            self._write_unlocked(jobs)
        return job

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._locked():
            jobs = self._read_unlocked()
            job = jobs.get(job_id)
            if job is None:
                return None
            job.update(fields)
            job["updated_at"] = utc_now()
            self._write_unlocked(jobs)
            return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._locked():
            return self._read_unlocked().get(job_id)

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._locked():
            jobs = list(self._read_unlocked().values())
        jobs.sort(key=lambda job: job.get("created_at", ""), reverse=True)
        return jobs[:limit]


document_job_tracker = DocumentJobTracker(get_settings().DOCUMENT_JOBS_FILE)
