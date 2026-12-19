from fastapi import Request


async def get_injetion(request:Request):
    return request.state.injetion



