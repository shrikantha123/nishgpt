import logging
import uuid
from pathlib import Path

import aiofiles
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status

from dependency.injetion_sevice import get_injetion
from settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Injetion"])

READ_CHUNK_SIZE = 1024 * 1024  # 1 MB


async def _ingest_and_cleanup(injetion_service, file_path: Path, source: str) -> None:
    """Background task: ingest the saved PDF, then always delete the temp file."""
    try:
        await injetion_service.run_injetion(file_path, source=source)
    except Exception:
        logger.exception("Ingestion failed for %s", source)
    finally:
        file_path.unlink(missing_ok=True)


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def file_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    injetion_service=Depends(get_injetion),
):
    """Save an uploaded PDF, validate it, and ingest it in the background."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only .pdf files are supported")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4()
    file_path = upload_dir / f"{file_id}.pdf"

    try:
        async with aiofiles.open(file_path, "wb") as buffer:
            while chunk := await file.read(READ_CHUNK_SIZE):
                await buffer.write(chunk)

        # Validate synchronously so bad files get a 400 (PDFValidationError handler).
        await injetion_service.validate_pdf(file_path)
    except OSError as exc:
        file_path.unlink(missing_ok=True)
        logger.exception("Failed to save upload")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to save file"
        ) from exc
    except BaseException:
        file_path.unlink(missing_ok=True)
        raise

    background_tasks.add_task(_ingest_and_cleanup, injetion_service, file_path, filename)
    return {"file_id": str(file_id), "filename": filename, "status": "accepted"}
