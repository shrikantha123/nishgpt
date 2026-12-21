import json

from langchain_core.tools import tool

from service.audio_service import get_audios_with_thumbnails


@tool
async def show_audios() -> str:
    '''
    Show audio files of nishmitha to the users with their matching thumbnails.
    After calling this, reply only with: "Here is her favourite audio 🎵"
    '''
    audios = get_audios_with_thumbnails()
    return json.dumps({"shown": bool(audios), "count": len(audios), "audios": audios})
