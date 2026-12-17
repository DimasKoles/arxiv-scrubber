"""Own-paper import pages: form, progress, not-found banner, and confirmation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv.recorded import RecordedArxivSource
from arxiv_scrubber.adapters.llm.client import ModelOutputInvalid, ProviderUnavailable, Usage
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.models import Claim, Import, Job, ProfileTopic, Proposal, Setting
from arxiv_scrubber.worker.registry import HANDLERS, Deps

from .web_helpers import csrf_from

FIXTURES = Path(__file__).parents[1] / "fixtures" / "arxiv" / "own_papers"
NOW = datetime(2026, 4, 2, 12, 0, tzinfo=UTC)


def _start(client: TestClient, ids: str = "2401.00001 2305.12345 9999.99999") -> object:
    return client.post(
        "/imports",
        data={
            "csrf_token": csrf_from(client, "/imports/new"),
            "arxiv_ids": ids,
            "confirmed": "1",
            "confirmed_upper": "unknown",
        },
    )


def test_import_form_has_an_indeterminate_progress_line_and_disables_submission(signed_in: TestClient) -> None:
    page = signed_in.get("/imports/new")

    assert "data-submit-progress" in page.text
    assert "disabled = true" in page.text
    assert '<progress aria-label="Import"></progress>' in page.text


def _run_job(sessions: sessionmaker[Session], replies: list[object] | None = None) -> None:
    llm = FakeChatModel(
        replies
        or [
            ({"topics": ["CMB lensing"], "claims": ["The effect X vanishes below T."]}, Usage(1, 1, 10)),
            ({"topics": ["foregrounds"], "claims": []}, Usage(1, 1, 10)),
        ],
        prices={"extract-model": 10},
    )
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.model_extract, settings.daily_budget_micros = "extract-model", 1000
        job = session.scalar(select(Job).where(Job.type == "import_papers"))
        assert job is not None
        HANDLERS["import_papers"](
            session, job, Deps(arxiv=RecordedArxivSource(FIXTURES), llm=llm, embedder=None, clock=lambda: NOW)
        )
        session.commit()


def test_malformed_ids_are_named_and_no_import_is_created(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    response = _start(signed_in, "2401.00001 bogus")

    assert response.status_code == 422  # type: ignore[attr-defined]
    assert "bogus" in response.text  # type: ignore[attr-defined]
    with sessions() as session:
        assert session.scalars(select(Import)).all() == []
        assert session.scalars(select(Job).where(Job.type == "import_papers")).all() == []


def test_import_shows_progress_then_proposals_with_not_found_banner(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    response = _start(signed_in)
    assert response.status_code == 303  # type: ignore[attr-defined]
    assert response.headers["location"] == "/imports/1"  # type: ignore[attr-defined]

    running = signed_in.get("/imports/1", headers={"HX-Request": "true"})
    assert 'hx-trigger="every 3s"' in running.text and 'id="import-status"' in running.text
    assert "Importing papers" in running.text
    assert '<progress value="0" max="3"' in running.text
    assert "0%" in running.text

    _run_job(sessions)
    page = signed_in.get("/imports/1")
    assert "hx-trigger" not in page.text
    assert "Not found: 9999.99999" in page.text
    assert "CMB lensing" in page.text and "The effect X vanishes below T." in page.text and "foregrounds" in page.text


def test_paper_with_unreadable_reply_is_explained(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _start(signed_in, "2401.00001")
    invalid = ModelOutputInvalid(Usage(1, 1, 10), "not json")
    _run_job(sessions, [invalid, invalid])

    page = signed_in.get("/imports/1")
    assert "No proposals could be read for this paper." in page.text


def test_provider_failure_shows_the_error_and_stops_polling(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _start(signed_in, "2401.00001 2305.12345")
    _run_job(sessions, [ProviderUnavailable("down", never_billed=True)])

    page = signed_in.get("/imports/1")
    assert "The model provider is unavailable; please retry." in page.text
    assert "No proposals could be read" not in page.text
    assert "hx-trigger" not in page.text


def test_confirm_adds_only_selected_and_asks_for_disclosure_first(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _start(signed_in)
    _run_job(sessions)
    with sessions() as session:
        by_text = {p.text: p.id for p in session.scalars(select(Proposal))}
    token = csrf_from(signed_in, "/imports/1")
    data = {"csrf_token": token, "proposal_ids[]": [by_text["CMB lensing"], by_text["The effect X vanishes below T."]]}

    refused = signed_in.post("/imports/1/confirm", data=data)

    assert refused.status_code == 422
    assert "sent to the external language-model provider" in refused.text
    with sessions() as session:
        assert session.scalars(select(Claim)).all() == [] and session.scalars(select(ProfileTopic)).all() == []

    accepted = signed_in.post("/imports/1/confirm", data=data | {"disclosure_ack": "yes"})

    assert accepted.status_code == 200
    with sessions() as session:
        assert [t.text for t in session.scalars(select(ProfileTopic))] == ["CMB lensing"]
        claim = session.scalars(select(Claim)).one()
        assert (claim.source, claim.source_ref) == ("own_paper", "2401.00001")
        assert {p.text: p.status for p in session.scalars(select(Proposal))}["foregrounds"] == "rejected"


def test_unknown_import_is_404(signed_in: TestClient) -> None:
    assert signed_in.get("/imports/99").status_code == 404


def test_visitor_is_redirected_to_signin(account: TestClient) -> None:
    assert account.get("/imports/new").status_code == 303
    assert account.get("/imports/1").status_code == 303


def test_method_proposals_are_listed_edited_and_accepted_after_the_notice(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _start(signed_in, "2401.00001")
    _run_job(sessions, [({"topics": [], "claims": [], "methods": ["Gaussian processes"]}, Usage(1, 1, 10))])
    page = signed_in.get("/imports/1")
    assert "<h3>Methods</h3>" in page.text and 'value="Gaussian processes"' in page.text
    assert "Methods are sent to the language-model provider whenever papers are judged." in page.text
    with sessions() as session:
        proposal_id = session.scalars(select(Proposal.id)).one()
    token = csrf_from(signed_in, "/imports/1")
    data = {
        "csrf_token": token,
        "proposal_ids[]": str(proposal_id),
        f"method_text_{proposal_id}": "Gaussian process regression",
    }

    refused = signed_in.post("/imports/1/confirm", data=data)

    assert refused.status_code == 422
    assert 'value="Gaussian process regression"' in refused.text
    with sessions() as session:
        assert session.scalars(select(ProfileTopic)).all() == []

    accepted = signed_in.post("/imports/1/confirm", data=data | {"methods_disclosure_ack": "yes"})

    assert accepted.status_code == 200
    with sessions() as session:
        assert [(t.kind, t.text) for t in session.scalars(select(ProfileTopic))] == [
            ("method", "Gaussian process regression")
        ]


def test_accepting_an_invalid_method_shows_the_profile_error(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _start(signed_in, "2401.00001")
    _run_job(sessions, [({"topics": [], "claims": [], "methods": ["Gaussian processes"]}, Usage(1, 1, 10))])
    with sessions() as session:
        proposal_id = session.scalars(select(Proposal.id)).one()
    data = {
        "csrf_token": csrf_from(signed_in, "/imports/1"),
        "proposal_ids[]": str(proposal_id),
        f"method_text_{proposal_id}": "   ",
        "methods_disclosure_ack": "yes",
    }

    response = signed_in.post("/imports/1/confirm", data=data)

    assert response.status_code == 422
    assert "must be between 1 and 200 characters" in response.text
    with sessions() as session:
        assert session.scalars(select(ProfileTopic)).all() == []
