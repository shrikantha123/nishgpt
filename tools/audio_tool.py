import json
import logging

from langchain_core.tools import tool

from service.audio_service import get_audios_with_thumbnails


logger = logging.getLogger(__name__)


@tool
async def show_audios() -> str:
    '''
    Show audio files of nishmitha to the users with their matching thumbnails.
    After calling this, reply only with: "Here is her favourite audio 🎵"
    '''
    audios = get_audios_with_thumbnails()
    if not audios:
        logger.warning("No audio files found to show")
    else:
        logger.info("Showing %d audio files", len(audios))
    return json.dumps({"shown": bool(audios), "count": len(audios), "audios": audios})
