from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status

from dependency.injection_service import get_injetion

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


@router.get("/upload/{file_id}/status")
async def upload_status(file_id: str, injetion_service=Depends(get_injetion)):
    """Current stage, progress and final result of an upload."""
    job = injetion_service.jobs.get(file_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown file_id")
    return job.to_dict()
