from fastapi import Request


async def get_injetion(request: Request):
    # The service is created in main.py's lifespan and stored on the app.
    return request.app.state.injetion
