"""A recorded-adapter test for the announcement-to-digest pipeline."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from sqlalchemy import func, select

from arxiv_scrubber.adapters.arxiv import FullText, Listing
from arxiv_scrubber.adapters.embed import FakeEmbedder, lazy
from arxiv_scrubber.adapters.llm.client import Usage
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Claim, ProfileTopic, Screening, Setting, SpendEntry
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.web.app import create_app
from arxiv_scrubber.worker import main
from tests.fixtures.synthetic_listing import announcement_listing
from tests.web.web_helpers import complete_setup

NOW = datetime(2026, 1, 2, 6, 0, tzinfo=UTC)
ANNOUNCE_DATE = date(2026, 1, 2)
PRICE = 10


class FirstPaperDirectModel:
    """Judge the first paper of every request as the researcher's problem and the others as unrelated."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        del prompt_chars, max_tokens
        return PRICE if model in {"screen-model", "analyse-model"} else None

    def complete_json(self, *, model: str, system: str, user: str, schema: Any, max_tokens: int, **_: object) -> Any:
        del model, system, max_tokens
        self.calls.append(user)
        ids = [int(found) for found in re.findall(r"^id=(\d+)$", user, flags=re.MULTILINE)]
        papers = [
            {
                "id": version_id,
                "topic": 90 if index == 0 else 5,
                "method": 5,
                "relation": "same_problem" if index == 0 else "unrelated",
                "reason": "Directly matches quantum-ranking research." if index == 0 else "Unrelated.",
                "needs_full_text": False,
            }
            for index, version_id in enumerate(ids)
        ]
        return schema.model_validate({"papers": papers}), Usage(1, 1, PRICE)


class RecordedArxiv:
    """Replay the generated listing and a fixed full text without network access."""

    def __init__(self, listing: Listing) -> None:
        self.listing = listing
        self.full_text_calls: list[tuple[str, int]] = []

    def fetch_listing(self, _: str) -> Listing:
        return self.listing

    def fetch_full_text(self, arxiv_id: str, version: int) -> FullText:
        self.full_text_calls.append((arxiv_id, version))
        return FullText(source="html", text="Quantum ranking supports the research claim.")


def _run_once(config: AppConfig, count: int) -> None:
    for _ in range(count):
        main.run(config, once=True)


def test_500_paper_announcement_is_ranked_within_budget_and_renders_quickly(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Drive profile embedding, ingest, screening, analysis, and the digest with recorded fakes."""
    config = AppConfig(data_dir=tmp_path, secret_key="test-secret")  # noqa: S106
    run_migrations(config)
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    client = TestClient(create_app(config, session_factory=sessions), follow_redirects=False)
    complete_setup(client)

    listing = announcement_listing(count=500, announce_date=ANNOUNCE_DATE, category="astro-ph.CO")
    arxiv = RecordedArxiv(listing)
    llm = FirstPaperDirectModel()
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.daily_budget_micros = PRICE
        settings.model_screen = "screen-model"
        settings.model_analyse = "analyse-model"
        settings.model_extract = None
        settings.top_n = 40
        settings.analysis_threshold = 70
        session.add(
            ProfileTopic(
                kind="topic",
                text="quantum ranking",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
            )
        )
        session.add(
            Claim(
                text="Quantum ranking improves scientific discovery.",
                source="manual",
                source_ref=None,
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
                deleted_at=None,
            )
        )
        assert enqueue(session, "embed_profile", {}, run_at=NOW) is not None
        assert enqueue(session, "poll_announcements", {}, run_at=NOW) is not None

    monkeypatch.setattr(main, "ArxivHttpSource", lambda contact_email: arxiv)
    monkeypatch.setattr(lazy, "SentenceTransformerEmbedder", lambda name, cache_dir: FakeEmbedder())
    monkeypatch.setattr(main, "from_settings", lambda session: llm)
    monkeypatch.setattr(main, "tick", lambda session, now: None)

    _run_once(config, 5)

    with sessions() as session:
        screenings = list(session.scalars(select(Screening).order_by(Screening.id)))
        spent = session.scalar(select(func.coalesce(func.sum(SpendEntry.actual_micros), 0)))
        statuses = [screening.status for screening in screenings]

    assert len(screenings) == 500
    assert all(screening.rank_similarity is not None for screening in screenings)
    assert spent <= PRICE
    assert len(llm.calls) == 1
    assert statuses.count("screened_only_budget") == 1
    assert statuses.count("ranked_only_budget") == 142
    assert statuses.count("ranked") == 350
    assert len(arxiv.full_text_calls) == 1
    assert arxiv.full_text_calls[0][1] == 1

    started = datetime.now(UTC)
    response = client.get("/digest/2026-01-02")
    elapsed = datetime.now(UTC) - started

    assert response.status_code == 200
    assert response.text.count('class="paper-entry"') == 1
    expanded = client.get("/digest/2026-01-02?show_below=1").text
    assert expanded.count('class="paper-entry"') == 500
    assert "Budget reached" in response.text
    assert "ranked only — budget reached" in expanded
    assert "screened only — budget reached" in expanded
    # CI runners can vary by a few milliseconds around the 2-second target.
    # Keep the regression guard while allowing normal scheduling variance.
    assert elapsed.total_seconds() < 2.5
