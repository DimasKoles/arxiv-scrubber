"""Own-paper imports: recorded arXiv lookups, a fake model, and confirmed-only additions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv import ArxivUnavailable
from arxiv_scrubber.adapters.arxiv.recorded import RecordedArxivSource
from arxiv_scrubber.adapters.llm.client import ProviderUnavailable, Usage
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    Claim,
    Import,
    ImportItem,
    Job,
    ProfileTopic,
    Proposal,
    Researcher,
    Setting,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import ClaimInvalid, ImportInvalid, ProfileInvalid
from arxiv_scrubber.services.imports import confirm_proposals, run_import, start_import
from arxiv_scrubber.services.prompts import PAPER_EXTRACT_SYSTEM
from arxiv_scrubber.worker.registry import HANDLERS, Deps

NOW = datetime(2026, 4, 2, 12, 0, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"
FIXTURES = Path(__file__).parents[1] / "fixtures" / "arxiv" / "own_papers"
IDS = "2401.00001 2305.12345 9999.99999"


@contextmanager
def _tx(sessions: sessionmaker[Session]) -> Iterator[Session]:
    with sessions() as session:
        yield session
        session.commit()


def _sessions(tmp_path: Path, *, budget: int = 1000) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=budget,
                model_extract="extract-model",
                top_n=2,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at=STAMP,
            )
        )
        session.add(Researcher(id=1, username="r", password_hash="x", created_at=STAMP))  # noqa: S106
    return sessions


def _llm() -> FakeChatModel:
    return FakeChatModel(
        [
            ({"topics": ["CMB lensing"], "claims": ["The effect X vanishes below T."]}, Usage(1, 1, 10)),
            ({"topics": ["foregrounds"], "claims": []}, Usage(1, 1, 10)),
        ],
        prices={"extract-model": 10},
    )


def _run(session: Session, llm: FakeChatModel | None, source: object | None = None) -> Import:
    record = start_import(session, IDS, now=NOW)
    job = session.scalar(select(Job).where(Job.type == "import_papers"))
    assert job is not None and job.idempotency_key == f"import:{record.id}"
    deps = Deps(arxiv=source or RecordedArxivSource(FIXTURES), llm=llm, embedder=None, clock=lambda: NOW)
    HANDLERS["import_papers"](session, job, deps)
    return record


def test_import_proposes_for_found_ids_names_unknown_and_adds_only_confirmed(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _llm()
    with _tx(sessions) as session:
        record = _run(session, llm)
        assert record.status == "ready"
        action = session.scalars(select(Action).where(Action.kind == "import")).one()
        assert action.unit_count == 3
        statuses = {i.arxiv_id: i.status for i in session.scalars(select(ImportItem))}
        assert statuses == {"2401.00001": "done", "2305.12345": "done", "9999.99999": "not_found"}
        proposals = list(session.scalars(select(Proposal).order_by(Proposal.id)))
        assert {(p.arxiv_id, p.kind, p.text) for p in proposals} == {
            ("2401.00001", "topic", "CMB lensing"),
            ("2401.00001", "claim", "The effect X vanishes below T."),
            ("2305.12345", "topic", "foregrounds"),
        }
        assert all(p.status == "proposed" for p in proposals)
        assert session.scalars(select(Claim)).all() == [] and session.scalars(select(ProfileTopic)).all() == []
        chosen = [p.id for p in proposals if p.kind == "claim" or p.text == "CMB lensing"]
        assert confirm_proposals(session, record.id, chosen, disclosure_acknowledged=True) == 2

    assert len(llm.calls) == 2
    assert llm.calls[0]["system"] == PAPER_EXTRACT_SYSTEM
    assert "topics" in PAPER_EXTRACT_SYSTEM and "claims" in PAPER_EXTRACT_SYSTEM
    assert "<draft_text>" not in PAPER_EXTRACT_SYSTEM
    assert llm.calls[0]["max_tokens"] and "CMB lensing paper" in str(llm.calls[0]["user"])
    with _tx(sessions) as session:
        assert [t.text for t in session.scalars(select(ProfileTopic))] == ["CMB lensing"]
        claim = session.scalars(select(Claim)).one()
        assert (claim.text, claim.source, claim.source_ref) == (
            "The effect X vanishes below T.",
            "own_paper",
            "2401.00001",
        )
        researcher = session.get(Researcher, 1)
        assert researcher is not None and researcher.claims_disclosure_ack_at is not None
        statuses = {p.text: p.status for p in session.scalars(select(Proposal))}
        assert statuses["foregrounds"] == "rejected" and statuses["CMB lensing"] == "confirmed"


def test_claim_confirmation_needs_disclosure_and_adds_nothing_without_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = _run(session, _llm())
        ids = [p.id for p in session.scalars(select(Proposal))]
        with pytest.raises(ClaimInvalid):
            confirm_proposals(session, record.id, ids, disclosure_acknowledged=False)
        session.rollback()
    with _tx(sessions) as session:
        assert session.scalars(select(Claim)).all() == [] and session.scalars(select(ProfileTopic)).all() == []
        assert {p.status for p in session.scalars(select(Proposal))} == {"proposed"}


def test_papers_beyond_the_budget_are_marked_budget_reached(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=10)
    with _tx(sessions) as session:
        record = _run(session, _llm())
        assert record.status == "ready"
        statuses = {i.arxiv_id: i.status for i in session.scalars(select(ImportItem))}
        assert statuses == {"2401.00001": "done", "2305.12345": "budget_reached", "9999.99999": "not_found"}


def test_exhausted_lookup_retries_fail_the_import_with_a_reason(tmp_path: Path) -> None:
    class Down:
        calls = 0

        def lookup(self, ids: list[str]) -> dict[str, None]:
            Down.calls += 1
            raise ArxivUnavailable("arXiv request failed; please retry.")

    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = start_import(session, IDS, now=NOW)
        run_import(session, record.id, source=Down(), llm=_llm(), now=NOW, sleep=lambda _: None)  # type: ignore[arg-type]
        assert (record.status, record.last_error) == ("failed", "arXiv request failed; please retry.")
    assert Down.calls == 3


def test_rerun_skips_identifiers_already_done(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _llm()
    with _tx(sessions) as session:
        record = _run(session, llm)
        run_import(session, record.id, source=RecordedArxivSource(FIXTURES), llm=llm, now=NOW)
        assert len(session.scalars(select(Proposal)).all()) == 3
    assert len(llm.calls) == 2


def test_provider_failure_fails_the_import_and_keeps_finished_papers(tmp_path: Path) -> None:
    llm = FakeChatModel(
        [
            ({"topics": ["CMB lensing"], "claims": []}, Usage(1, 1, 10)),
            ProviderUnavailable("down", never_billed=True),
        ],
        prices={"extract-model": 10},
    )
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = _run(session, llm)
        assert (record.status, record.last_error) == ("failed", "The model provider is unavailable; please retry.")
        statuses = {i.arxiv_id: i.status for i in session.scalars(select(ImportItem))}
        assert statuses == {"2401.00001": "done", "2305.12345": "found", "9999.99999": "not_found"}
        assert len(session.scalars(select(Proposal)).all()) == 1


def test_duplicate_spellings_of_one_identifier_are_looked_up_once(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = start_import(session, "2401.00001 arXiv:2401.00001, 2305.12345", now=NOW)
        ids = [
            i.arxiv_id
            for i in session.scalars(
                select(ImportItem).where(ImportItem.import_id == record.id).order_by(ImportItem.id)
            )
        ]
        assert ids == ["2401.00001", "2305.12345"]


def test_confirm_while_the_import_is_running_changes_nothing(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = _run(session, _llm())
        proposal_ids = [p.id for p in session.scalars(select(Proposal))]
        record.status = "running"
        assert confirm_proposals(session, record.id, proposal_ids, disclosure_acknowledged=True) == 0
        assert {p.status for p in session.scalars(select(Proposal))} == {"proposed"}


@pytest.mark.parametrize("text", ["", "   ", "2401.00001 not-an-id"])
def test_invalid_identifiers_create_no_import_or_job(tmp_path: Path, text: str) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        with pytest.raises(ImportInvalid) as caught:
            start_import(session, text, now=NOW)
        assert caught.value.message.code == (
            "import.identifiers_required" if not text.strip() else "import.identifiers_invalid"
        )
        if text.strip():
            assert caught.value.message.params["identifiers"] == "not-an-id"
        assert session.scalars(select(Import)).all() == [] and session.scalars(select(Job)).all() == []


def _method_llm(*methods: list[str]) -> FakeChatModel:
    replies: list[object] = [({"topics": [], "claims": [], "methods": found}, Usage(1, 1, 10)) for found in methods]
    return FakeChatModel(replies, prices={"extract-model": 10})


def _method_proposals(session: Session) -> list[Proposal]:
    return list(session.scalars(select(Proposal).where(Proposal.kind == "method").order_by(Proposal.id)))


def test_import_saves_method_proposals_and_skips_methods_already_in_the_profile(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _method_llm(["Gaussian processes", " Bayesian inference ", "bayesian INFERENCE"], [])
    with _tx(sessions) as session:
        session.add(ProfileTopic(kind="method", text="gaussian PROCESSES", created_at=STAMP, updated_at=STAMP))
        record = _run(session, llm)
        assert record.status == "ready"
        assert {i.arxiv_id: i.status for i in session.scalars(select(ImportItem))}["2305.12345"] == "done"
        assert [(p.arxiv_id, p.text, p.status) for p in _method_proposals(session)] == [
            ("2401.00001", "Bayesian inference", "proposed")
        ]
    assert "methods" in PAPER_EXTRACT_SYSTEM


def test_a_reply_without_methods_still_succeeds(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = _run(session, _llm())
        assert record.status == "ready" and _method_proposals(session) == []


def test_accepted_methods_join_the_profile_after_the_one_time_notice(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = _run(session, _method_llm(["Gaussian processes", "Wavelet transform"], []))
        session.commit()
        first, second = (p.id for p in _method_proposals(session))
        with pytest.raises(ProfileInvalid) as caught:
            confirm_proposals(session, record.id, [first], disclosure_acknowledged=False)
        assert caught.value.message.code == "profile.methods_disclosure_confirm"
        session.rollback()
    with _tx(sessions) as session:
        assert session.scalars(select(ProfileTopic)).all() == []
        record = session.scalars(select(Import)).one()
        added = confirm_proposals(
            session,
            record.id,
            [first, second],
            disclosure_acknowledged=False,
            methods_disclosure_acknowledged=True,
            edited_methods={second: "  Wavelet transforms "},
        )
        assert added == 2
    with _tx(sessions) as session:
        profile = session.scalars(select(ProfileTopic).order_by(ProfileTopic.id)).all()
        assert [(t.kind, t.text) for t in profile] == [
            ("method", "Gaussian processes"),
            ("method", "Wavelet transforms"),
        ]
        researcher = session.get(Researcher, 1)
        assert researcher is not None and researcher.methods_disclosure_ack_at is not None
        assert {p.status for p in _method_proposals(session)} == {"confirmed"}


def test_accepting_an_invalid_method_raises_the_profile_error_and_adds_nothing(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        record = _run(session, _method_llm(["Gaussian processes"], []))
        session.commit()
        (proposal,) = _method_proposals(session)
        with pytest.raises(ProfileInvalid) as caught:
            confirm_proposals(
                session,
                record.id,
                [proposal.id],
                disclosure_acknowledged=False,
                methods_disclosure_acknowledged=True,
                edited_methods={proposal.id: "x" * 201},
            )
        assert caught.value.message.code == "profile.method_length"
        session.rollback()
    with _tx(sessions) as session:
        assert session.scalars(select(ProfileTopic)).all() == []
        assert [p.status for p in _method_proposals(session)] == ["proposed"]
