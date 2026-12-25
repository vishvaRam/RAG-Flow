import asyncio
import os
import shutil
import tempfile
from typing import Any, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from pydantic import BaseModel

from app.core.logging import logger
from app.services.document import document_service
from app.services.job_tracker import document_job_tracker, utc_now

router = APIRouter(prefix="/documents", tags=["Documents"])


class DocumentJobResponse(BaseModel):
    job_id: str
    operation: Literal["upload", "delete"]
    filename: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    chunks_processed: int | None = None
    message: str | None = None
    error: str | None = None
    metadata: dict[str, Any] | None = None


def sanitize(val: str | None) -> str | None:
    if not val:
        return None
    cleaned = val.strip()
    return None if cleaned.lower() in {"none", "null", "string", ""} else cleaned


async def _run_upload_job(
    job_id: str,
    tmp_path: str,
    filename: str,
    metadata: dict[str, Any],
    overwrite: bool = False,
) -> None:
    document_job_tracker.update(job_id, status="running", started_at=utc_now())
    try:
        with open(tmp_path, "rb") as staged_file:
            staged_upload = UploadFile(file=staged_file, filename=filename)
            result = await document_service.process_and_index_pdf(
                staged_upload, metadata, overwrite=overwrite
            )
    except Exception as err:
        logger.exception(f"Upload job {job_id} failed for '{filename}'")
        document_job_tracker.update(
            job_id,
            status="failed",
            error=str(err),
            message=f"Failed to parse and index document '{filename}'.",
            finished_at=utc_now(),
        )
    else:
        messages = {
            "indexed": f"Successfully parsed and indexed {result.chunks_indexed} chunk(s).",
            "replaced": f"Replaced existing document with {result.chunks_indexed} chunk(s).",
            "unchanged": "Document already indexed (matching content hash).",
            "skipped": (
                f"Skipped '{filename}': already indexed with different content. "
                "Set overwrite=true to replace it."
            ),
        }
        document_job_tracker.update(
            job_id,
            status="completed",
            chunks_processed=result.chunks_indexed,
            message=messages[result.status],
            finished_at=utc_now(),
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def _run_delete_job(job_id: str, filename: str) -> None:
    document_job_tracker.update(job_id, status="running", started_at=utc_now())
    try:
        count = await document_service.delete_document(filename)
    except Exception as err:
        logger.exception(f"Delete job {job_id} failed for '{filename}'")
        document_job_tracker.update(
            job_id,
            status="failed",
            error=str(err),
            message=f"Failed to delete document '{filename}'.",
            finished_at=utc_now(),
        )
        return

    if count == 0:
        message = f"No document chunks found for filename '{filename}'."
        document_job_tracker.update(
            job_id,
            status="failed",
            error=message,
            message=message,
            finished_at=utc_now(),
        )
    else:
        document_job_tracker.update(
            job_id,
            status="completed",
            chunks_processed=count,
            message=f"Successfully deleted {count} chunk(s) from the vector database.",
            finished_at=utc_now(),
        )


@router.get("/jobs", response_model=list[DocumentJobResponse])
async def list_document_jobs(limit: int = 100):
    return document_job_tracker.list(limit=limit)


@router.get("/jobs/{job_id}", response_model=DocumentJobResponse)
async def get_document_job(job_id: str):
    job = document_job_tracker.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentJobResponse,
)
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    exam: str | None = Form(None, description="Target Exam: JEE, NEET, UPSC, CBSE"),
    subject: str | None = Form(
        None, description="Subject: Physics, Chemistry, Mathematics, Biology"
    ),
    overwrite: bool = Form(
        False,
        description="Replace existing chunks for this filename when content changed.",
    ),
):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Invalid file format. Only PDF files are supported."
        )

    meta: dict[str, Any] = {}
    if c_exam := sanitize(exam):
        meta["exam"] = c_exam.upper()
    if c_subj := sanitize(subject):
        meta["subject"] = c_subj.capitalize()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp_path = tmp.name
    try:
        with open(tmp_path, "wb") as tmp:
            await asyncio.to_thread(shutil.copyfileobj, file.file, tmp)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    job = document_job_tracker.create("upload", filename, metadata=meta or None)
    background_tasks.add_task(
        _run_upload_job, job["job_id"], tmp_path, filename, meta, overwrite
    )
    return job


@router.delete(
    "/{filename}",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentJobResponse,
)
async def delete_pdf(filename: str, background_tasks: BackgroundTasks):
    job = document_job_tracker.create("delete", filename)
    background_tasks.add_task(_run_delete_job, job["job_id"], filename)
    return job
