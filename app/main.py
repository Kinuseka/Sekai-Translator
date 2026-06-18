from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import admin, history, jobs, translate
from app.core.config import get_settings
from app.core.errors import PipelineError
from app.core.logging import configure_logging
from app.gui import routes as gui_routes
from app.pipeline.runner import PipelineRunner
from app.storage.job_store import JobStore


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title=settings.app_name)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = settings
    app.state.pipeline_runner = PipelineRunner(settings)
    app.state.job_store = JobStore()

    app.include_router(translate.router)
    app.include_router(jobs.router)
    app.include_router(history.router)
    app.include_router(admin.router)
    app.include_router(gui_routes.router)

    @app.exception_handler(PipelineError)
    async def pipeline_error_handler(_, exc: PipelineError) -> JSONResponse:
        return JSONResponse(status_code=400, content=exc.as_dict())

    return app


app = create_app()
