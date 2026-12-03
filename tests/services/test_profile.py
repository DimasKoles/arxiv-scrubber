"""Interest-profile service behaviour specific to profile methods."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Claim, ProfileTopic, Researcher, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services import profile as profile_service
from arxiv_scrubber.services.profile import fingerprint, save_profile


def test_save_profile_strips_methods_before_storing_them(tmp_path: Path) -> None:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions: sessionmaker[Session] = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add_all(
            [
                Researcher(id=1, username="researcher", password_hash="hash", created_at="now"),  # noqa: S106
                Setting(
                    id=1,
                    daily_budget_micros=1,
                    top_n=1,
                    analysis_threshold=1,
                    embedding_model="embed",
                    profile_revision=0,
                    updated_at="now",
                ),
            ]
        )
        save_profile(
            session,
            ["cs.AI"],
            [],
            [],
            ["  Bayesian inference  "],
            methods_disclosure_acknowledged=True,
        )

    with sessions() as session:
        assert session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == "method")).all() == [
            "Bayesian inference"
        ]


def test_fingerprint_is_stable_under_reordering_and_whitespace(tmp_path: Path) -> None:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions: sessionmaker[Session] = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add_all(
            [
                ProfileTopic(kind="topic", text="  Cosmic   microwave background ", created_at="now", updated_at="now"),
                ProfileTopic(kind="keyword", text="lensing", created_at="now", updated_at="now"),
                ProfileTopic(kind="method", text="Bayesian   inference", created_at="now", updated_at="now"),
                Claim(
                    text="  Result   A ",
                    source="manual",
                    source_ref=None,
                    created_at="now",
                    updated_at="now",
                    deleted_at=None,
                ),
            ]
        )
        first = fingerprint(session)
        session.query(ProfileTopic).delete()
        session.query(Claim).delete()
        session.add_all(
            [
                Claim(
                    text="Result A",
                    source="manual",
                    source_ref=None,
                    created_at="now",
                    updated_at="now",
                    deleted_at=None,
                ),
                ProfileTopic(kind="method", text="  Bayesian inference  ", created_at="now", updated_at="now"),
                ProfileTopic(kind="keyword", text=" lensing ", created_at="now", updated_at="now"),
                ProfileTopic(kind="topic", text="Cosmic microwave background", created_at="now", updated_at="now"),
            ]
        )
        assert fingerprint(session) == first


def test_fingerprint_changes_with_the_judge_prompt_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions: sessionmaker[Session] = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(ProfileTopic(kind="topic", text="lensing", created_at="now", updated_at="now"))
        first = fingerprint(session)
        monkeypatch.setattr(profile_service, "JUDGE_PROMPT_VERSION", profile_service.JUDGE_PROMPT_VERSION + 1)
        assert fingerprint(session) != first
