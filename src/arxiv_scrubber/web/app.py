"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from decimal import Decimal
from threading import Thread

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.sessions import SessionMiddleware
from starlette.staticfiles import StaticFiles

from arxiv_scrubber.adapters.arxiv.taxonomy import fetch_taxonomy_page
from arxiv_scrubber.adapters.embed import LazyEmbedder
from arxiv_scrubber.adapters.llm.client import set_price_writer
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.adapters.store.provider_prices import save as save_provider_prices
from arxiv_scrubber.config import AppConfig, load_config
from arxiv_scrubber.services import ask as ask_service
from arxiv_scrubber.web import (
    actions,
    ask,
    auth,
    categories,
    claims,
    connections,
    digest,
    drafts,
    estimates,
    feedback,
    i18n_routes,
    imports,
    journal,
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
    is_local_host,
    is_signed_in,
    sign_in_local_development_request,
    sign_in_without_password,
    signin_redirect,
)
from arxiv_scrubber.web.middleware import locale_middleware
from arxiv_scrubber.web.templating import WEB_DIR

SESSION_MAX_AGE = 14 * 24 * 3600
_PUBLIC_PATHS = frozenset({"/signin", "/setup", "/language", "/healthz"})
_LOG = logging.getLogger(__name__)


def _is_public(path: str) -> bool:
    return path in _PUBLIC_PATHS or path.startswith("/static/")


def _warm_ask_embedder(sessions: sessionmaker[Session], embedder: LazyEmbedder) -> None:
    """Load the question embedder after startup when it can be used immediately."""
    try:
        with sessions() as session:
            if not ask_service.has_corpus(session):
                return
            settings = session.get(Setting, 1)
            embedder.use_model(settings.embedding_model if settings is not None else None)
            _ = embedder.dim
    except Exception:
        _LOG.warning("embedding model warm-up failed", exc_info=True)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    Thread(
        target=_warm_ask_embedder,
        args=(app.state.session_factory, app.state.ask_embedder),
        name="embedding-warmup",
        daemon=True,
    ).start()
    yield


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
        lifespan=_lifespan,
    )
    app.state.config = config
    app.state.session_factory = session_factory
    set_price_writer(lambda base_url, prices: _save_prices(session_factory, base_url, prices))
    app.state.taxonomy_fetcher = fetch_taxonomy_page
    app.state.ask_embedder = LazyEmbedder(config.data_dir / "models")

    @app.middleware("http")
    async def require_session(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Default-deny: only the public paths answer a visitor, whatever the path or method."""
        if (
            _is_public(request.url.path)
            or is_signed_in(request)
            or sign_in_local_development_request(request)
            or sign_in_without_password(request)
        ):
            return await call_next(request)
        return signin_redirect(request)

    app.middleware("http")(locale_middleware)

    if config.local_development:

        @app.middleware("http")
        async def require_local_host(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            if not is_local_host(request):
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
    app.include_router(ask.router)
    app.include_router(actions.router)
    app.include_router(estimates.router)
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
    app.include_router(journal.router)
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


def _save_prices(sessions: sessionmaker[Session], base_url: str, prices: dict[str, tuple[Decimal, Decimal]]) -> None:
    with sessions.begin() as session:
        save_provider_prices(session, base_url, prices)


def create_app_from_environment() -> FastAPI:
    """Uvicorn factory: build the application from environment configuration."""
    return create_app(load_config())
