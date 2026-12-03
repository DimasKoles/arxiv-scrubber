"""Interest-profile routes."""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Researcher,
    Review,
)
from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.services.profile import METHODS_DISCLOSURE_MESSAGE, save_profile
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()


@router.get("/profile")
def profile_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Show the persisted interest profile."""
    return _page(request, session)


@router.post("/profile")
def save_profile_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
    categories: Annotated[list[str] | None, Form(alias="categories[]")] = None,
    topics: Annotated[str, Form()] = "",
    keywords: Annotated[str, Form()] = "",
    methods: Annotated[str, Form()] = "",
    method_categories: Annotated[str, Form()] = "",
    methods_disclosure_ack: Annotated[str | None, Form()] = None,
) -> Response:
    """Validate and save the profile synchronously."""
    category_values = _categories(categories or [])
    topic_values = _lines(topics)
    keyword_values = _lines(keywords)
    method_values = _method_lines(methods)
    method_category_values = _lines(method_categories)
    values = {
        "categories": "\n".join(category_values),
        "topics": topics,
        "keywords": keywords,
        "methods": methods,
        "method_categories": method_categories,
    }
    try:
        save_profile(
            session,
            category_values,
            topic_values,
            keyword_values,
            method_values,
            method_category_values,
            methods_disclosure_acknowledged=methods_disclosure_ack == "yes",
        )
        session.commit()
    except ProfileInvalid as error:
        session.rollback()
        return _page(
            request,
            session,
            status_code=422,
            values=values,
            errors={_error_field(error): render_message(error.message, translator(request))},
        )
    return _page(request, session, flash=[("info", translator(request).gettext("Profile saved"))])


def _page(
    request: Request,
    session: Session,
    *,
    status_code: int = 200,
    values: dict[str, str] | None = None,
    errors: dict[str, str] | None = None,
    flash: list[tuple[str, str]] | None = None,
) -> Response:
    if values is None:
        category_values = session.scalars(select(ProfileCategory.category).order_by(ProfileCategory.category)).all()
        topics = session.scalars(
            select(ProfileTopic.text).where(ProfileTopic.kind == "topic").order_by(ProfileTopic.id)
        ).all()
        keywords = session.scalars(
            select(ProfileTopic.text).where(ProfileTopic.kind == "keyword").order_by(ProfileTopic.id)
        ).all()
        methods = session.scalars(
            select(ProfileTopic.text).where(ProfileTopic.kind == "method").order_by(ProfileTopic.id)
        ).all()
        method_categories = session.scalars(
            select(ProfileMethodCategory.category).order_by(ProfileMethodCategory.category)
        ).all()
        values = {
            "categories": "\n".join(category_values),
            "topics": "\n".join(topics),
            "keywords": "\n".join(keywords),
            "methods": "\n".join(methods),
            "method_categories": "\n".join(method_categories),
        }
    researcher = session.get(Researcher, 1)
    latest_review = session.scalar(select(Review).order_by(Review.id.desc()).limit(1))
    disclosure_needed = bool(values.get("methods")) and (
        researcher is not None and researcher.methods_disclosure_ack_at is None
    )
    return render(
        request,
        "profile.html",
        status_code=status_code,
        show_nav=True,
        values=values,
        errors=errors or {},
        flash=flash or [],
        disclosure_needed=disclosure_needed,
        methods_disclosure_message=render_message(METHODS_DISCLOSURE_MESSAGE, translator(request)),
        latest_review=latest_review,
    )


def _categories(values: list[str]) -> list[str]:
    return list(dict.fromkeys(code for value in values for code in re.split(r"[,\s]+", value) if code))


def _lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


def _method_lines(value: str) -> list[str]:
    if not value:
        return []
    return [line.strip() for line in value.splitlines()]


def _error_field(error: ProfileInvalid) -> str:
    code = error.message.code
    if code.startswith("profile.method_category"):
        return "method_categories"
    if code.startswith("profile.method"):
        return "methods"
    if error.message.params.get("kind") == "topic":
        return "topics"
    if error.message.params.get("kind") == "keyword":
        return "keywords"
    return "categories"
