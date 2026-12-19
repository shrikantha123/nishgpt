from fastapi import UploadFile, Depends, File
from settings import settings
import os
import aiofiles
from pathlib import Path
from fastapi import HTTPException, APIRouter
import uuid
from fastapi import BackgroundTasks
from dependency.injetion_sevice import get_injetion

router = APIRouter(tags=["Injetion"])

@router.post("/upload")
async def file_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...), injetion_services = Depends(get_injetion)):
    try:
        temp_fileid=uuid.uuid4()
        file_path = Path(settings.UPLOAD_DIR)/f"{temp_fileid}.pdf"

        try:
            with aiofiles.open(file_path, "wb") as buffer:
                while content := await file.read(1024):
                    await buffer.write(content)

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")            


