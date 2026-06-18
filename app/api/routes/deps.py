from fastapi import Request

from app.core.config import Settings
from app.pipeline.runner import PipelineRunner
from app.storage.job_store import JobStore


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_runner(request: Request) -> PipelineRunner:
    return request.app.state.pipeline_runner


def get_job_store(request: Request) -> JobStore:
    return request.app.state.job_store
