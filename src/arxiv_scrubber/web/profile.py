"""Interest-profile routes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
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
from arxiv_scrubber.services.categories import add_custom_category, last_sync, remove_custom_category
from arxiv_scrubber.services.overview import onboarding_state
from arxiv_scrubber.services.profile import METHODS_DISCLOSURE_MESSAGE, save_profile
from arxiv_scrubber.web.categories import build_picker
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


@dataclass(frozen=True)
class ProfileForm:
    """The posted profile form: parsed lists for saving and the raw text for showing it again."""

    categories: list[str]
    topics: str
    keywords: str
    methods: str
    method_categories: list[str]
    methods_disclosure_ack: bool

    @property
    def values(self) -> dict[str, str]:
        return {
            "categories": "\n".join(self.categories),
            "topics": self.topics,
            "keywords": self.keywords,
            "methods": self.methods,
            "method_categories": "\n".join(self.method_categories),
        }


def read_profile_form(
    categories: Annotated[list[str] | None, Form(alias="categories[]")] = None,
    topics: Annotated[str, Form()] = "",
    keywords: Annotated[str, Form()] = "",
    methods: Annotated[str, Form()] = "",
    method_categories: Annotated[list[str] | None, Form()] = None,
    methods_disclosure_ack: Annotated[str | None, Form()] = None,
) -> ProfileForm:
    return ProfileForm(
        categories=_categories(categories or []),
        topics=topics,
        keywords=keywords,
        methods=methods,
        method_categories=_codes(method_categories or []),
        methods_disclosure_ack=methods_disclosure_ack == "yes",
    )


@router.post("/profile")
def save_profile_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
    form: Annotated[ProfileForm, Depends(read_profile_form)],
) -> Response:
    """Validate and save the profile synchronously."""
    try:
        save_profile(
            session,
            form.categories,
            _lines(form.topics),
            _lines(form.keywords),
            _method_lines(form.methods),
            form.method_categories,
            methods_disclosure_acknowledged=form.methods_disclosure_ack,
        )
        session.commit()
    except ProfileInvalid as error:
        session.rollback()
        field = _error_field(error)
        return _page(
            request,
            session,
            status_code=422,
            values=form.values,
            errors={field: render_message(error.message, translator(request))},
            first_invalid_field=field,
        )
    return _page(
        request,
        session,
        flash=[("info", translator(request).gettext("Profile saved"))],
        next_step=_next_step(session),
    )


@router.post("/profile/categories/custom", dependencies=[Depends(require_researcher)])
def add_custom_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    form: Annotated[ProfileForm, Depends(read_profile_form)],
    custom_code: Annotated[str, Form()] = "",
    custom_name: Annotated[str, Form()] = "",
) -> Response:
    """Add a custom category code to the picker without saving the rest of the form."""
    try:
        add_custom_category(session, custom_code, custom_name)
        session.commit()
    except ProfileInvalid as error:
        session.rollback()
        return _page(
            request,
            session,
            status_code=422,
            values=form.values,
            errors={"custom_code": render_message(error.message, translator(request))},
            first_invalid_field="custom_code",
            custom={"code": custom_code, "name": custom_name},
        )
    message = translator(request).gettext("Category %(code)s added to the list. Select it and save the profile.")
    return _page(request, session, values=form.values, flash=[("info", message % {"code": custom_code.strip()})])


@router.post("/profile/categories/custom/remove", dependencies=[Depends(require_researcher)])
def remove_custom_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    form: Annotated[ProfileForm, Depends(read_profile_form)],
    remove_code: Annotated[str, Form()] = "",
) -> Response:
    """Remove an unused custom category without saving the rest of the form."""
    try:
        remove_custom_category(session, remove_code)
        session.commit()
    except ProfileInvalid as error:
        session.rollback()
        return _page(
            request,
            session,
            status_code=422,
            values=form.values,
            errors={"custom_code": render_message(error.message, translator(request))},
            first_invalid_field="custom_code",
        )
    message = translator(request).gettext("Category %(code)s removed from the list.")
    return _page(request, session, values=form.values, flash=[("info", message % {"code": remove_code})])


def _page(
    request: Request,
    session: Session,
    *,
    status_code: int = 200,
    values: dict[str, str] | None = None,
    errors: dict[str, str] | None = None,
    flash: list[tuple[str, str]] | None = None,
    first_invalid_field: str | None = None,
    custom: dict[str, str] | None = None,
    next_step: str | None = None,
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
    disclosure_needed = researcher is not None and researcher.methods_disclosure_ack_at is None
    translations = translator(request)
    subscribed = _categories(values["categories"].splitlines())
    chosen_methods = _codes(values["method_categories"].splitlines())
    synced_at = last_sync(session)
    return render(
        request,
        "profile.html",
        status_code=status_code,
        show_nav=True,
        values=values,
        errors=errors or {},
        flash=flash or [],
        next_step=next_step,
        first_invalid_field=first_invalid_field,
        disclosure_needed=disclosure_needed,
        methods_disclosure_message=render_message(METHODS_DISCLOSURE_MESSAGE, translator(request)),
        latest_review=latest_review,
        category_picker=build_picker(session, translations, subscribed),
        method_picker=build_picker(session, translations, chosen_methods, disabled=subscribed),
        custom=custom or {"code": "", "name": ""},
        synced_at=datetime.fromisoformat(synced_at.replace("Z", "+00:00")) if synced_at else None,
    )


def _next_step(session: Session) -> str | None:
    """The onboarding step after a saved profile (``connection`` or ``review``), or ``None`` when none is left."""
    state = onboarding_state(session)
    if not state.profile_ready:
        return None
    if not state.connection_ready:
        return "connection"
    if not state.review_or_digest:
        return "review"
    return None


def _codes(values: list[str]) -> list[str]:
    return [code for value in values for code in re.split(r"[,\s]+", value) if code]


def _categories(values: list[str]) -> list[str]:
    return list(dict.fromkeys(_codes(values)))


def _lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


def _method_lines(value: str) -> list[str]:
    if not value:
        return []
    return [line.strip() for line in value.splitlines()]


def _error_field(error: ProfileInvalid) -> str:
    code = error.message.code
    if code == "profile.methods_disclosure_confirm":
        return "methods_disclosure_ack"
    if code.startswith("profile.method_category"):
        return "method_categories"
    if code.startswith("profile.method"):
        return "methods"
    if error.message.params.get("kind") == "topic":
        return "topics"
    if error.message.params.get("kind") == "keyword":
        return "keywords"
    return "categories"
