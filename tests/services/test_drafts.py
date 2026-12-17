"""Draft consent, extraction and confirmation (AC-06, AC-07)."""

from __future__ import annotations

import json
import logging
import stat
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm import from_settings
from arxiv_scrubber.adapters.llm.client import ModelOutputInvalid, ProviderUnavailable, Usage
from arxiv_scrubber.adapters.llm.factory import ModelSelection
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    Claim,
    Draft,
    DraftConsent,
    Job,
    ProfileTopic,
    Proposal,
    Researcher,
    RoleBinding,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import ClaimInvalid, DraftInvalid, ProfileInvalid
from arxiv_scrubber.services.drafts import (
    MAX_UPLOAD_BYTES,
    DraftUnavailable,
    confirm_proposals,
    consent_target,
    delete_draft,
    extract_draft,
    give_consent,
    save_upload,
)
from arxiv_scrubber.worker.registry import HANDLERS, Deps

NOW = datetime(2026, 1, 2, 6, 0, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"
PRICE = 10
USAGE = Usage(prompt_tokens=1, completion_tokens=1, cost_micros=PRICE)
SECRET_SENTENCE = "Our unpublished result shows the widget constant is exactly seven"  # noqa: S105
DRAFT_TEXT = " ".join([SECRET_SENTENCE + "."] * 12)


def _pdf_with_content(content: bytes) -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    document = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, object_data in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{number} 0 obj\n".encode() + object_data + b"\nendobj\n")
    xref_offset = len(document)
    document.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    document.extend(b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:]))
    document.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
    return bytes(document)


def _text_pdf(text: str = DRAFT_TEXT) -> bytes:
    return _pdf_with_content(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())


def _scanned_pdf() -> bytes:
    return _pdf_with_content(b"q 100 0 0 100 72 720 cm BI /W 1 /H 1 /BPC 8 /CS /G /F [/AHx] ID ff> EI Q")


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=10_000,
                model_extract="extract-model",
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=1,
                updated_at=STAMP,
            )
        )
        session.add(Researcher(id=1, username="r", password_hash="x", created_at=STAMP))  # noqa: S106
    return sessions


def _model(*claims: list[str] | Exception) -> FakeChatModel:
    replies: list[object] = [claim if isinstance(claim, Exception) else ({"claims": claim}, USAGE) for claim in claims]
    return FakeChatModel(replies, prices={"extract-model": PRICE})


def _upload(session: Session, tmp_path: Path, data: bytes, name: str = "draft.pdf") -> Draft:
    return save_upload(session, tmp_path, name, [data], now=NOW)


def test_upload_is_stored_without_consent_and_never_sent(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _model()
    with sessions.begin() as session:
        draft = _upload(session, tmp_path, _text_pdf(), "../../evil name.pdf")
        draft_id = draft.id
        assert draft.consent_at is None and draft.status == "stored"
        assert draft.filename == "evil name.pdf"
        assert Path(draft.stored_path) == tmp_path / "drafts" / f"{draft_id}.pdf"
        assert stat.S_IMODE(Path(draft.stored_path).stat().st_mode) == 0o600
        assert session.scalars(select(Job)).all() == []

    with sessions.begin() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)

    assert llm.calls == []
    with sessions() as session:
        stored = session.get(Draft, draft_id)
        assert stored is not None and stored.status == "stored" and stored.consent_at is None
        assert session.scalars(select(Proposal)).all() == []


def test_consent_queues_extraction_once(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
    with sessions.begin() as session:
        give_consent(session, draft_id, now=NOW)
        give_consent(session, draft_id, now=NOW)
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.consent_at is not None and draft.status == "queued"
        action = session.scalars(select(Action).where(Action.kind == "draft_extraction")).one()
        assert action.unit_count == 1
        jobs = session.scalars(select(Job)).all()
        assert [(job.type, job.idempotency_key, json.loads(job.payload)) for job in jobs] == [
            ("extract_draft", f"extract:{draft_id}", {"draft_id": draft_id})
        ]


def test_readable_draft_yields_proposals_and_confirmed_ones_become_claims(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _model(["Claim A.", "  Claim   B ", "Claim A.", ""])
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)

    with sessions() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)
        session.commit()

    assert len(llm.calls) == 1
    assert SECRET_SENTENCE in str(llm.calls[0]["user"])
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "done" and draft.error is None
        proposals = session.scalars(select(Proposal).order_by(Proposal.id)).all()
        assert [(p.text, p.kind, p.status, p.draft_id, p.import_id) for p in proposals] == [
            ("Claim A.", "claim", "proposed", draft_id, None),
            ("Claim B", "claim", "proposed", draft_id, None),
        ]
        assert session.scalars(select(Claim)).all() == []

    with sessions.begin() as session:
        added = confirm_proposals(session, draft_id, [proposals[1].id], disclosure_acknowledged=True)
    assert added == 1
    with sessions() as session:
        claims = session.scalars(select(Claim)).all()
        assert [(c.text, c.source, c.source_ref) for c in claims] == [("Claim B", "draft", str(draft_id))]
        assert [p.status for p in session.scalars(select(Proposal).order_by(Proposal.id))] == ["proposed", "confirmed"]


def test_confirming_without_a_selection_or_disclosure_adds_nothing(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
    with sessions() as session:
        extract_draft(session, draft_id, llm=_model(["Claim A."]), job_id=None, now=NOW)
        session.commit()
        proposal_id = session.scalars(select(Proposal.id)).one()

        with pytest.raises(DraftInvalid):
            confirm_proposals(session, draft_id, [], disclosure_acknowledged=True)
        with pytest.raises(DraftInvalid):
            confirm_proposals(session, draft_id, [proposal_id + 100], disclosure_acknowledged=True)
        with pytest.raises(ClaimInvalid) as caught:
            confirm_proposals(session, draft_id, [proposal_id], disclosure_acknowledged=False)
        assert caught.value.message.code == "claim.disclosure_confirm"
        session.rollback()
        assert session.scalars(select(Claim)).all() == []


def test_scanned_pdf_is_unreadable_with_a_reason_and_no_proposals(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _model()
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _scanned_pdf()).id
        give_consent(session, draft_id, now=NOW)

    with sessions.begin() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)

    assert llm.calls == []
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "unreadable"
        assert draft.error is not None and "no extractable text" in draft.error
        assert session.scalars(select(Proposal)).all() == []


def test_upload_rejects_non_pdf_empty_and_oversized_files_and_keeps_nothing(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    oversized = [b"%PDF-" + b"x" * 1024] * (MAX_UPLOAD_BYTES // 1024 + 1)
    with sessions() as session:
        for chunks, code in (
            ([b"MZ not a document"], "draft.file_not_pdf"),
            ([b"%PD", b"F"], "draft.file_not_pdf"),
            ([], "draft.file_empty"),
            (oversized, "draft.file_too_large"),
        ):
            with pytest.raises(DraftInvalid) as caught:
                save_upload(session, tmp_path, "x.pdf", chunks, now=NOW)
            assert caught.value.message.code == code
        assert session.scalars(select(Draft)).all() == []
    assert list((tmp_path / "drafts").iterdir()) == []


def test_pdf_magic_split_across_chunks_is_accepted(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    data = _text_pdf()
    with sessions.begin() as session:
        draft = save_upload(session, tmp_path, "x.pdf", [data[:2], data[2:]], now=NOW)
        assert draft.size_bytes == len(data)


def test_provider_failure_retries_and_the_handler_gives_up_on_the_last_attempt(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
    handler = HANDLERS["extract_draft"]

    for attempts, expected in ((1, "extracting"), (5, "failed")):
        llm = _model(ProviderUnavailable("down"))
        with sessions() as session:
            job = session.scalars(select(Job)).one()
            job.attempts, job.max_attempts = attempts, 5
            deps = Deps(arxiv=None, llm=llm, embedder=None, clock=lambda: NOW)
            if attempts < 5:
                with pytest.raises(DraftUnavailable):
                    handler(session, job, deps)
            else:
                handler(session, job, deps)
            session.commit()
            draft = session.get(Draft, draft_id)
            assert draft is not None and draft.status == expected


def test_invalid_model_output_marks_the_draft_failed(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
    llm = _model(ModelOutputInvalid(USAGE, "nope"), ModelOutputInvalid(USAGE, "nope"))

    with sessions() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)
        session.commit()

    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "failed" and draft.error
        assert session.scalars(select(Proposal)).all() == []


def test_delete_removes_the_draft_its_proposals_and_its_file(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        draft = _upload(session, tmp_path, _text_pdf())
        draft_id, path = draft.id, Path(draft.stored_path)
        session.add(Proposal(draft_id=draft_id, kind="claim", text="c", status="proposed", created_at=STAMP))
    assert path.exists()

    with sessions.begin() as session:
        delete_draft(session, draft_id)

    assert not path.exists()
    with sessions() as session:
        assert session.scalars(select(Draft)).all() == [] and session.scalars(select(Proposal)).all() == []


def test_extraction_never_logs_the_draft_text(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
    caplog.set_level(logging.DEBUG)

    with sessions() as session:
        extract_draft(session, draft_id, llm=_model(["Claim A."]), job_id=None, now=NOW)
        session.commit()

    assert caplog.records
    assert "widget constant" not in caplog.text and "Claim A" not in caplog.text


def _provider(reply: dict[str, object], requests: list[httpx.Request]) -> httpx.Client:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "extract-model", "pricing": {"prompt": "0", "completion": "0.000001"}}]}
            )
        content = json.dumps(reply)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "cost": 0.000012},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(respond))


def _consented_draft_with_provider(sessions: sessionmaker[Session], tmp_path: Path) -> int:
    with sessions.begin() as session:
        setting = session.get(Setting, 1)
        assert setting is not None
        setting.provider_base_url, setting.provider_api_key = "https://provider.test/v1", "test-key"
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
    return draft_id


def _run_worker_handler(sessions: sessionmaker[Session], client: httpx.Client) -> None:
    with sessions() as session:
        job = session.scalars(select(Job)).one()
        job.attempts, job.max_attempts = 1, 5
        # Without role bindings the worker gives a job the client of the saved provider settings (``_job_deps``).
        llm = from_settings(session, client=client)
        HANDLERS["extract_draft"](session, job, Deps(arxiv=None, llm=llm, embedder=None, clock=lambda: NOW))
        session.commit()


def test_worker_handler_uses_the_client_of_the_provider_settings(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    draft_id = _consented_draft_with_provider(sessions, tmp_path)
    requests: list[httpx.Request] = []

    _run_worker_handler(sessions, _provider({"claims": ["The widget constant is seven."]}, requests))

    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "done"
        assert [proposal.text for proposal in session.scalars(select(Proposal))] == ["The widget constant is seven."]
    assert any(request.url.path == "/v1/chat/completions" for request in requests)


def test_worker_handler_reads_drafts_through_the_reading_role_not_the_legacy_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = _sessions(tmp_path)
    draft_id = _consented_draft_with_provider(sessions, tmp_path)  # a legacy provider key is saved as well
    with sessions.begin() as session:
        connection = AIConnection(
            kind="api",
            preset="openai",
            label="Reader",
            base_url="https://reader.test/v1",
            api_key="reader-key",
            cost_class="priced",
            status="working",
            created_at=STAMP,
        )
        session.add(connection)
        session.flush()
        session.add(RoleBinding(role="reading", connection_id=connection.id, model="extract-model", evaluated=1))
        # Consent is per connection (ARXI-123): the draft may go only to a connection it was consented for.
        session.add(DraftConsent(draft_id=draft_id, connection_id=connection.id, consented_at=STAMP))
        connection_id = connection.id

    selected_draft_ids: list[int | None] = []

    def selected_model(session: Session, stage: str, *, draft_id: int | None = None) -> ModelSelection:
        selected_draft_ids.append(draft_id)
        return ModelSelection(_model(["Claim A."]), "extract-model", session.get(AIConnection, 1))

    monkeypatch.setattr(
        "arxiv_scrubber.services.drafts.model_for",
        selected_model,
    )

    with sessions() as session:
        job = session.scalars(select(Job)).one()
        job.attempts, job.max_attempts = 1, 5
        # With role bindings ``_job_deps`` leaves the client unset, so the handler must not build its own.
        HANDLERS["extract_draft"](session, job, Deps(arxiv=None, llm=None, embedder=None, clock=lambda: NOW))
        session.commit()

    with sessions() as session:
        assert session.scalars(select(SpendEntry.connection_id)).all() == [connection_id]
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "done"
    assert selected_draft_ids == [draft_id]


def test_overlong_claim_in_a_reply_is_rejected_and_creates_no_proposals(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    draft_id = _consented_draft_with_provider(sessions, tmp_path)

    _run_worker_handler(sessions, _provider({"claims": ["x" * 501]}, []))

    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "failed" and draft.error
        assert session.scalars(select(Proposal)).all() == []


def test_a_claim_of_exactly_500_characters_is_accepted(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    draft_id = _consented_draft_with_provider(sessions, tmp_path)

    _run_worker_handler(sessions, _provider({"claims": ["x" * 500]}, []))

    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "done"
        assert [len(proposal.text) for proposal in session.scalars(select(Proposal))] == [500]


def _method_model(claims: list[str], methods: list[str]) -> FakeChatModel:
    return FakeChatModel([({"claims": claims, "methods": methods}, USAGE)], prices={"extract-model": PRICE})


def test_draft_without_consent_makes_no_call_and_proposes_no_methods(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _method_model(["Claim A."], ["Gaussian processes"])
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id

    with sessions.begin() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)

    assert llm.calls == []
    with sessions() as session:
        assert session.scalars(select(Proposal)).all() == []
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "stored"


def test_consented_draft_proposes_methods_and_accepting_them_updates_the_profile(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = _method_model(["Claim A."], [" Gaussian  processes", "gaussian processes", "Known method", ""])
    with sessions.begin() as session:
        session.add(ProfileTopic(kind="method", text="known METHOD", created_at=STAMP, updated_at=STAMP))
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
    with sessions() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)
        session.commit()

    with sessions() as session:
        proposals = session.scalars(select(Proposal).order_by(Proposal.id)).all()
        assert [(p.kind, p.text) for p in proposals] == [("claim", "Claim A."), ("method", "Gaussian processes")]
    claim_id, method_id = (p.id for p in proposals)
    with sessions.begin() as session:
        with pytest.raises(ProfileInvalid) as caught:
            confirm_proposals(session, draft_id, [method_id], disclosure_acknowledged=False)
        assert caught.value.message.code == "profile.methods_disclosure_confirm"
    with sessions.begin() as session:
        added = confirm_proposals(
            session,
            draft_id,
            [claim_id, method_id],
            disclosure_acknowledged=True,
            methods_disclosure_acknowledged=True,
            edited_methods={method_id: "Gaussian process regression"},
        )
        assert added == 2
    with sessions() as session:
        methods = session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == "method")).all()
        assert sorted(methods) == ["Gaussian process regression", "known METHOD"]
        assert [c.source for c in session.scalars(select(Claim))] == ["draft"]
        assert {p.status for p in session.scalars(select(Proposal))} == {"confirmed"}


def _connection(session: Session, connection_id: int, preset: str, label: str) -> None:
    session.add(
        AIConnection(
            id=connection_id,
            kind="api",
            preset=preset,
            label=label,
            base_url=None,
            api_key="key",
            cost_class="free",
            status="working",
            last_error=None,
            tested_at=None,
            created_at=STAMP,
        )
    )


def _bind_reading(session: Session, connection_id: int) -> None:
    binding = session.get(RoleBinding, "reading")
    if binding is None:
        session.add(RoleBinding(role="reading", connection_id=connection_id, model="extract-model", evaluated=1))
    else:
        binding.connection_id = connection_id


def _two_connections(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "Free router")
        _connection(session, 2, "openai", "OpenAI key")
        session.flush()
        _bind_reading(session, 1)


def test_consent_names_the_connection_and_its_policy_and_is_stored_per_connection(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    _two_connections(sessions)
    with sessions.begin() as session:
        target = consent_target(session)
        assert target is not None and target.connection_id == 1 and target.label == "Free router"
        assert target.policy.code == "draft.policy.openrouter_free"
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)

    with sessions() as session:
        assert [(c.draft_id, c.connection_id) for c in session.scalars(select(DraftConsent))] == [(draft_id, 1)]


def test_a_draft_is_not_sent_after_rebinding_until_the_researcher_consents_again(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    _two_connections(sessions)
    llm = _model(["Claim A."])
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
        _bind_reading(session, 2)

    with sessions.begin() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)

    assert llm.calls == []
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.status == "stored"

    with sessions.begin() as session:
        give_consent(session, draft_id, now=NOW)
    with sessions() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)
        session.commit()

    assert len(llm.calls) == 1
    with sessions() as session:
        assert {c.connection_id for c in session.scalars(select(DraftConsent))} == {1, 2}
        assert session.scalar(select(Draft.status)) == "done"


def test_rebinding_back_to_the_consented_connection_sends_without_a_new_consent(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    _two_connections(sessions)
    llm = _model(["Claim A."])
    with sessions.begin() as session:
        draft_id = _upload(session, tmp_path, _text_pdf()).id
        give_consent(session, draft_id, now=NOW)
        _bind_reading(session, 2)
    with sessions.begin() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)
        _bind_reading(session, 1)

    with sessions.begin() as session:
        give_consent(session, draft_id, now=NOW)
    with sessions() as session:
        extract_draft(session, draft_id, llm=llm, job_id=None, now=NOW)
        session.commit()

    assert len(llm.calls) == 1
    with sessions() as session:
        assert [c.connection_id for c in session.scalars(select(DraftConsent))] == [1]
