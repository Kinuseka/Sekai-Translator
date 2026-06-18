from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from app.api.schemas.pipeline import JobResponse, JobResult, TranslateRequest, TranslateResponse


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobRecord:
    job_id: str
    status: str
    created_at: datetime
    updated_at: datetime
    request: TranslateRequest
    image_bytes: bytes
    response: TranslateResponse | None = None
    error: dict | None = None


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = Lock()

    def create_job(self, request: TranslateRequest, image_bytes: bytes) -> JobRecord:
        now = utc_now()
        record = JobRecord(
            job_id=str(uuid4()),
            status="pending",
            created_at=now,
            updated_at=now,
            request=request,
            image_bytes=image_bytes,
        )
        with self._lock:
            self._jobs[record.job_id] = record
        return record

    def get(self, job_id: str) -> JobRecord | None:
        return self._jobs.get(job_id)

    def list(self) -> list[JobRecord]:
        return sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)

    def set_running(self, job_id: str) -> None:
        record = self._jobs[job_id]
        record.status = "running"
        record.updated_at = utc_now()

    def set_complete(self, job_id: str, response: TranslateResponse) -> None:
        record = self._jobs[job_id]
        record.status = "completed"
        record.response = response
        record.error = None
        record.updated_at = utc_now()

    def set_failed(self, job_id: str, error: dict) -> None:
        record = self._jobs[job_id]
        record.status = "failed"
        record.error = error
        record.updated_at = utc_now()

    def to_job_response(self, record: JobRecord) -> JobResponse:
        result = None
        if record.response is not None or record.error is not None:
            result = JobResult(
                request=record.request,
                response=record.response,
                error=record.error,
            )
        return JobResponse(
            job_id=record.job_id,
            status=record.status,
            created_at=record.created_at,
            updated_at=record.updated_at,
            result=result,
        )
