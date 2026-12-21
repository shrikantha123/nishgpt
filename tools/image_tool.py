import json

from langchain_core.tools import tool

from service.image_service import get_images


@tool
async def show_images(number_of_images: int | None = 3) -> str:
    '''
    Show images of nishmitha to the users based on the number of images requested.
    After calling this, reply only with: "Here are her images 😊"
    '''
    count = 3 if number_of_images is None else number_of_images
    urls = get_images(count)
    return json.dumps({"shown": bool(urls), "count": len(urls), "images": urls})
