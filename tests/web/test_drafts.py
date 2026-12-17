"""Drafts pages: upload, consent gate, status, confirmation, deletion (AC-06, AC-07)."""

from __future__ import annotations

from pathlib import Path
from re import search

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Claim,
    Draft,
    DraftConsent,
    Job,
    ProfileTopic,
    Proposal,
    Researcher,
    RoleBinding,
)

from .web_helpers import add_working_connection, confirm_dialog, csrf_from, require_confirmation

PDF = b"%PDF-1.4\n% not really readable\n"


def _upload(client: TestClient, data: bytes = PDF, name: str = "draft-v3.pdf") -> object:
    token = csrf_from(client, "/drafts")
    return client.post("/drafts", data={"csrf_token": token}, files={"file": (name, data, "application/pdf")})


def _draft_id(response: object) -> int:
    match = search(r"/drafts/(\d+)$", response.headers["location"])  # type: ignore[attr-defined]
    assert match is not None
    return int(match.group(1))


def test_upload_stores_the_draft_and_explains_that_consent_is_needed(
    signed_in: TestClient, sessions: sessionmaker[Session], config: object
) -> None:
    add_working_connection(sessions)
    response = _upload(signed_in)

    assert response.status_code == 303  # type: ignore[attr-defined]
    draft_id = _draft_id(response)
    page = signed_in.get(f"/drafts/{draft_id}")
    assert "This draft is not analysed: a draft is never sent to api.example.test without your consent." in page.text
    assert "Send this draft to api.example.test" in page.text
    listing = signed_in.get("/drafts")
    assert "draft-v3.pdf" in listing.text and "consent needed" in listing.text
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.consent_at is None and draft.status == "stored"
        assert Path(draft.stored_path).read_bytes() == PDF
        assert session.scalars(select(Job)).all() == []


def test_consent_queues_extraction_and_shows_the_running_fragment(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    draft_id = _draft_id(_upload(signed_in))
    token = csrf_from(signed_in, f"/drafts/{draft_id}")

    refused = signed_in.post(f"/drafts/{draft_id}/consent", data={"csrf_token": token, "confirm": "no"})
    assert refused.status_code == 422
    with sessions() as session:
        assert session.scalars(select(Job)).all() == []

    response = signed_in.post(
        f"/drafts/{draft_id}/consent",
        data={"csrf_token": token, "confirm": "yes", "confirmed": "1", "confirmed_upper": "unknown"},
    )

    assert response.status_code == 303
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.consent_at is not None and draft.status == "queued"
        assert [job.idempotency_key for job in session.scalars(select(Job))] == [f"extract:{draft_id}"]
    fragment = signed_in.get(f"/drafts/{draft_id}", headers={"HX-Request": "true"})
    assert 'id="draft-status"' in fragment.text and "hx-trigger" in fragment.text
    assert "<html" not in fragment.text


def test_unreadable_draft_shows_the_reason_and_no_proposals(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    draft_id = _draft_id(_upload(signed_in))
    with sessions.begin() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None
        draft.consent_at, draft.status = "2026-01-01T00:00:00Z", "unreadable"
        draft.error = "The file has no extractable text (it looks like a scanned image)."

    page = signed_in.get(f"/drafts/{draft_id}")

    assert "Could not read this file: The file has no extractable text" in page.text
    assert "proposal_ids[]" not in page.text and "hx-trigger" not in page.text


def test_rejected_uploads_return_422_and_store_nothing(
    signed_in: TestClient, sessions: sessionmaker[Session], config: object
) -> None:
    not_pdf = _upload(signed_in, b"PK\x03\x04 a zip", "notes.pdf")
    empty = _upload(signed_in, b"", "empty.pdf")

    assert not_pdf.status_code == 422 and "Only PDF documents are accepted." in not_pdf.text  # type: ignore[attr-defined]
    assert empty.status_code == 422  # type: ignore[attr-defined]
    with sessions() as session:
        assert session.scalars(select(Draft)).all() == []


def test_confirming_proposals_adds_only_the_selected_claims(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    draft_id = _draft_id(_upload(signed_in))
    with sessions.begin() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None
        draft.consent_at, draft.status = "2026-01-01T00:00:00Z", "done"
        for text in ("Claim one", "Claim two"):
            session.add(
                Proposal(
                    draft_id=draft_id, kind="claim", text=text, status="proposed", created_at="2026-01-01T00:00:00Z"
                )
            )
    page = signed_in.get(f"/drafts/{draft_id}")
    assert "Claim one" in page.text and "Claim two" in page.text
    assert "Claim texts are sent to the external language-model provider" in page.text
    token = csrf_from(signed_in, f"/drafts/{draft_id}")
    with sessions() as session:
        first_id = session.scalars(select(Proposal.id).order_by(Proposal.id)).first()

    without_ack = signed_in.post(
        f"/drafts/{draft_id}/confirm", data={"csrf_token": token, "proposal_ids[]": str(first_id)}
    )
    assert without_ack.status_code == 422
    with sessions() as session:
        assert session.scalars(select(Claim)).all() == []

    done = signed_in.post(
        f"/drafts/{draft_id}/confirm",
        data={"csrf_token": token, "proposal_ids[]": str(first_id), "disclosure_ack": "yes"},
    )

    assert done.status_code == 200 and "1 research claim added" in done.text
    with sessions() as session:
        claims = session.scalars(select(Claim)).all()
        assert [(c.text, c.source, c.source_ref) for c in claims] == [("Claim one", "draft", str(draft_id))]
        assert session.get(Researcher, 1).claims_disclosure_ack_at is not None  # type: ignore[union-attr]
    remaining = signed_in.get(f"/drafts/{draft_id}").text
    assert "Claim two" in remaining and "Claim one" not in remaining


def test_delete_removes_the_draft_and_its_file(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    draft_id = _draft_id(_upload(signed_in))
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None
        path = Path(draft.stored_path)
    token = csrf_from(signed_in, f"/drafts/{draft_id}")

    response = signed_in.post(f"/drafts/{draft_id}/delete", data={"csrf_token": token})

    assert response.status_code == 303 and response.headers["location"] == "/drafts"
    assert not path.exists()
    assert signed_in.get(f"/drafts/{draft_id}").status_code == 404


def test_visitor_is_redirected_and_unknown_draft_is_404(client: TestClient, signed_in: TestClient) -> None:
    assert signed_in.get("/drafts/999").status_code == 404
    signed_in.cookies.clear()
    response = signed_in.get("/drafts")
    assert response.status_code == 303 and response.headers["location"].startswith("/signin")


def test_draft_method_proposals_are_edited_and_accepted_after_the_notice(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    draft_id = _draft_id(_upload(signed_in))
    with sessions.begin() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None
        draft.consent_at, draft.status = "2026-01-01T00:00:00Z", "done"
        session.add(
            Proposal(
                draft_id=draft_id, kind="method", text="Wavelets", status="proposed", created_at="2026-01-01T00:00:00Z"
            )
        )
    page = signed_in.get(f"/drafts/{draft_id}")
    assert 'value="Wavelets"' in page.text
    assert "Methods are sent to the language-model provider whenever papers are judged." in page.text
    with sessions() as session:
        proposal_id = session.scalars(select(Proposal.id)).one()
    data = {
        "csrf_token": csrf_from(signed_in, f"/drafts/{draft_id}"),
        "proposal_ids[]": str(proposal_id),
        f"method_text_{proposal_id}": "Wavelet transforms",
    }

    refused = signed_in.post(f"/drafts/{draft_id}/confirm", data=data)

    assert refused.status_code == 422 and 'value="Wavelet transforms"' in refused.text
    done = signed_in.post(f"/drafts/{draft_id}/confirm", data=data | {"methods_disclosure_ack": "yes"})

    assert done.status_code == 200 and "1 method added to your profile" in done.text
    with sessions() as session:
        assert [(t.kind, t.text) for t in session.scalars(select(ProfileTopic))] == [("method", "Wavelet transforms")]


def test_consent_page_names_the_reading_connection_and_its_policy(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="openrouter_free",
                label="Free router",
                base_url=None,
                api_key="key",
                cost_class="free",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.flush()
        session.add(RoleBinding(role="reading", connection_id=1, model="m", evaluated=1))
    draft_id = _draft_id(_upload(signed_in))

    page = signed_in.get(f"/drafts/{draft_id}")

    assert "a draft is never sent to Free router without your consent" in page.text
    assert "free models may keep what is sent to them or use it for training" in page.text
    token = csrf_from(signed_in, f"/drafts/{draft_id}")
    signed_in.post(f"/drafts/{draft_id}/consent", data={"csrf_token": token, "confirm": "yes"})
    with sessions() as session:
        assert [(c.draft_id, c.connection_id) for c in session.scalars(select(DraftConsent))] == [(draft_id, 1)]


def test_drafts_page_blocks_the_upload_before_submit_while_a_model_is_not_connected(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    blocked = signed_in.get("/drafts").text

    assert 'id="model-notice"' in blocked
    assert "No model is connected for: paper reading" in blocked
    assert '<a class="button" href="/connections">Connect a model</a>' in blocked
    assert '<button type="submit" disabled aria-describedby="model-notice">Upload</button>' in blocked

    add_working_connection(sessions)
    ready = signed_in.get("/drafts").text
    assert "model-notice" not in ready
    assert '<button type="submit">Upload</button>' in ready


def test_confirming_consent_queues_extraction(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    draft_id = _draft_id(_upload(signed_in))
    require_confirmation(sessions)
    asked = signed_in.post(
        f"/drafts/{draft_id}/consent",
        data={"csrf_token": csrf_from(signed_in, f"/drafts/{draft_id}"), "confirm": "yes"},
    )
    assert 'id="spend-confirmation"' in asked.text

    confirmed = confirm_dialog(signed_in, asked.text, htmx=False)

    assert confirmed.status_code == 303 and confirmed.headers["location"] == f"/drafts/{draft_id}"
    with sessions() as session:
        draft = session.get(Draft, draft_id)
        assert draft is not None and draft.consent_at is not None and draft.status == "queued"
