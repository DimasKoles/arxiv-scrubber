"""Request middleware for interface-language selection."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from arxiv_scrubber.i18n import negotiate
from arxiv_scrubber.web.deps import is_signed_in


async def locale_middleware(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Store the negotiated language and researcher's time zone on this request."""
    request.state.lang = negotiate(None, request.cookies.get("lang"), request.headers.get("accept-language"))
    time_zone = request.session.get("time_zone") if is_signed_in(request) else None
    request.state.time_zone = time_zone if isinstance(time_zone, str) else "UTC"
    return await call_next(request)
