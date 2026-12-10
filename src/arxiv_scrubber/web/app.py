"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.sessions import SessionMiddleware
from starlette.staticfiles import StaticFiles

from arxiv_scrubber.adapters.arxiv.taxonomy import fetch_taxonomy_page
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.config import AppConfig, load_config
from arxiv_scrubber.web import (
    auth,
    categories,
    claims,
    connections,
    digest,
    drafts,
    feedback,
    i18n_routes,
    imports,
    overview,
    papers,
    profile,
    review,
    schedule,
    search,
    settings,
    setup,
    status,
)
from arxiv_scrubber.web.deps import (
    SigninRequired,
    csrf_protect,
    is_signed_in,
    sign_in_local_development_request,
    signin_redirect,
)
from arxiv_scrubber.web.middleware import locale_middleware
from arxiv_scrubber.web.templating import WEB_DIR

SESSION_MAX_AGE = 14 * 24 * 3600
_PUBLIC_PATHS = frozenset({"/signin", "/setup", "/language", "/healthz"})
_LOCAL_DEVELOPMENT_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_public(path: str) -> bool:
    return path in _PUBLIC_PATHS or path.startswith("/static/")


def _is_local_development_host(request: Request) -> bool:
    """Accept only literal local Host names and addresses, with an optional port."""
    try:
        host = urlsplit("//" + request.headers.get("host", "")).hostname
    except ValueError:
        return False
    return host in _LOCAL_DEVELOPMENT_HOSTS


def create_app(config: AppConfig, *, session_factory: sessionmaker[Session] | None = None) -> FastAPI:  # noqa: A002
    """Build the web application; migrates the data file unless a session factory is supplied."""
    if not config.secret_key:
        raise ValueError("secret_key must be configured")
    if session_factory is None:
        run_migrations(config)
        session_factory = _make_session_factory(config)

    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        dependencies=[Depends(csrf_protect)],
    )
    app.state.config = config
    app.state.session_factory = session_factory
    app.state.taxonomy_fetcher = fetch_taxonomy_page

    @app.middleware("http")
    async def require_session(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Default-deny: only the public paths answer a visitor, whatever the path or method."""
        if _is_public(request.url.path) or is_signed_in(request) or sign_in_local_development_request(request):
            return await call_next(request)
        return signin_redirect(request)

    app.middleware("http")(locale_middleware)

    if config.local_development:

        @app.middleware("http")
        async def require_local_host(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            if not _is_local_development_host(request):
                return PlainTextResponse("Invalid host header", status_code=400)
            return await call_next(request)

    # Added after the authorization middleware so it wraps it and the session is loaded first.
    app.add_middleware(
        SessionMiddleware,
        secret_key=config.secret_key,
        session_cookie="session",
        max_age=SESSION_MAX_AGE,
        same_site="lax",
        https_only=config.session_https_only,
    )

    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    app.include_router(auth.router)
    app.include_router(profile.router)
    app.include_router(categories.router)
    app.include_router(review.router)
    app.include_router(connections.router)
    app.include_router(schedule.router)
    app.include_router(claims.router)
    app.include_router(drafts.router)
    app.include_router(imports.router)
    app.include_router(i18n_routes.router)
    app.include_router(setup.router)
    app.include_router(search.router)
    app.include_router(settings.router)
    app.include_router(status.router)
    app.include_router(digest.router)
    app.include_router(overview.router)
    app.include_router(papers.router)
    app.include_router(feedback.router)

    @app.exception_handler(SigninRequired)
    async def _signin_required(request: Request, _: SigninRequired) -> Response:
        return signin_redirect(request)

    @app.get("/healthz")
    def healthz() -> PlainTextResponse:
        """Liveness probe for Compose; reveals no data."""
        return PlainTextResponse("ok")

    return app


def _make_session_factory(config: AppConfig) -> sessionmaker[Session]:
    return session_factory(make_engine(config.data_dir / DATABASE_FILENAME))


def create_app_from_environment() -> FastAPI:
    """Uvicorn factory: build the application from environment configuration."""
    return create_app(load_config())
