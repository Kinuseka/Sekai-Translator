from fastapi import APIRouter, Depends

from app.api.routes.deps import get_job_store
from app.api.schemas.pipeline import JobResponse
from app.storage.job_store import JobStore

router = APIRouter(prefix="/v1", tags=["history"])


@router.get("/history", response_model=list[JobResponse])
def history(limit: int = 50, job_store: JobStore = Depends(get_job_store)) -> list[JobResponse]:
    records = job_store.list()[: max(limit, 1)]
    return [job_store.to_job_response(record) for record in records]
