from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

router = APIRouter(include_in_schema=False)


@router.get("/app")
async def upload_page() -> FileResponse:
    """Serve the upload page."""
    return FileResponse(FRONTEND_DIR / "index.html")
