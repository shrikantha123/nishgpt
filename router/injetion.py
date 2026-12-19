from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile, status

from dependency.injetion_sevice import get_injetion

router = APIRouter(tags=["Injetion"])


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def file_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    injetion_service=Depends(get_injetion),
):
    """Accept a PDF upload and ingest it in the background."""
    file_path = await injetion_service.save_upload(file)
    background_tasks.add_task(injetion_service.ingest_upload, file_path, file.filename)
    return {"file_id": file_path.stem, "filename": file.filename, "status": "accepted"}
