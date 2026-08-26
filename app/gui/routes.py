from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.pipeline.profiles import SUPPORTED_BACKENDS, profile_payload

router = APIRouter(tags=["gui"])

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))
DEFAULT_GUI_PROFILE = "koharu_full_parity"


@router.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/gui", status_code=302)


@router.get("/gui", response_class=HTMLResponse, include_in_schema=False)
def gui_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "profiles": profile_payload(),
            "available_backends": sorted(SUPPORTED_BACKENDS),
            "default_profile": DEFAULT_GUI_PROFILE,
        },
    )
