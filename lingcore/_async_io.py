"""Join filesystem work on cancellation so cleanup cannot race a worker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")


async def finish_io(
    operation: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs
) -> _T:
    """Join a bounded filesystem operation before propagating cancellation.

    Cancelling to_thread alone leaves its worker running. Always finish before
    rolling back the operation or releasing its workspace.
    """
    task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not cancelled:
                raise
    if cancelled:
        # Retrieve any worker exception, but preserve the caller's cancellation.
        if not task.cancelled():
            task.exception()
        raise asyncio.CancelledError
    return task.result()
