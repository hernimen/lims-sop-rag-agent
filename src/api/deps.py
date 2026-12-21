from collections.abc import Awaitable, Callable

from fastapi import Request


def get_agent_invoke(request: Request) -> Callable[[dict, dict | None], Awaitable[dict]]:
    return request.app.state.agent_invoke
