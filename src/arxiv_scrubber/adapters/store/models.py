"""Typed SQLAlchemy mappings for the application's regular SQLite tables."""

from __future__ import annotations

from sqlalchemy import Float, ForeignKey, Integer, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base for all regular (non-vector) storage models."""


class Researcher(Base):
    __tablename__ = "researchers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(Text)
    password_hash: Mapped[str] = mapped_column(Text)
    ui_language: Mapped[str | None] = mapped_column(Text)
    claims_disclosure_ack_at: Mapped[str | None] = mapped_column(Text)
    methods_disclosure_ack_at: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class Setting(Base):
    __tablename__ = "settings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    daily_budget_micros: Mapped[int] = mapped_column(Integer)
    question_limit_micros: Mapped[int] = mapped_column(Integer, server_default="200000")
    provider_base_url: Mapped[str | None] = mapped_column(Text)
    provider_api_key: Mapped[str | None] = mapped_column(Text)
    model_screen: Mapped[str | None] = mapped_column(Text)
    model_analyse: Mapped[str | None] = mapped_column(Text)
    model_extract: Mapped[str | None] = mapped_column(Text)
    top_n: Mapped[int] = mapped_column(Integer)
    analysis_threshold: Mapped[int] = mapped_column(Integer)
    embedding_model: Mapped[str] = mapped_column(Text)
    profile_revision: Mapped[int] = mapped_column(Integer)
    run_times: Mapped[str] = mapped_column(Text, server_default='["05:30"]')
    time_zone: Mapped[str] = mapped_column(Text, server_default="UTC")
    explanations_follow_ui: Mapped[int] = mapped_column(Integer, server_default="0")
    categories_synced_at: Mapped[str | None] = mapped_column(Text)
    confirm_threshold_micros: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[str] = mapped_column(Text)


class AIConnection(Base):
    __tablename__ = "ai_connections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(Text)
    preset: Mapped[str] = mapped_column(Text)
    label: Mapped[str] = mapped_column(Text)
    base_url: Mapped[str | None] = mapped_column(Text)
    api_key: Mapped[str | None] = mapped_column(Text)
    cost_class: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    test_model: Mapped[str | None] = mapped_column(Text)
    tested_at: Mapped[str | None] = mapped_column(Text)
    unavailable_until: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class RoleBinding(Base):
    __tablename__ = "role_bindings"
    role: Mapped[str] = mapped_column(Text, primary_key=True)
    connection_id: Mapped[int] = mapped_column(ForeignKey("ai_connections.id"))
    model: Mapped[str] = mapped_column(Text)
    evaluated: Mapped[int] = mapped_column(Integer)


class RoleBackup(Base):
    __tablename__ = "role_backups"
    role: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    connection_id: Mapped[int] = mapped_column(ForeignKey("ai_connections.id"))
    model: Mapped[str] = mapped_column(Text)
    allow_paid: Mapped[int] = mapped_column(Integer)


class RoleSwitch(Base):
    __tablename__ = "role_switches"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    role: Mapped[str] = mapped_column(Text)
    from_connection_id: Mapped[int] = mapped_column(ForeignKey("ai_connections.id"))
    to_connection_id: Mapped[int | None] = mapped_column(ForeignKey("ai_connections.id"))
    reason: Mapped[str] = mapped_column(Text)
    at: Mapped[str] = mapped_column(Text)


class ProviderPrice(Base):
    """The last provider price list shared by web and worker processes."""

    __tablename__ = "provider_prices"
    base_url: Mapped[str] = mapped_column(Text, primary_key=True)
    prices: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[str] = mapped_column(Text)


class SigninAttempt(Base):
    __tablename__ = "signin_attempts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attempted_at: Mapped[str] = mapped_column(Text)
    success: Mapped[int] = mapped_column(Integer)


class ProfileCategory(Base):
    __tablename__ = "profile_categories"
    category: Mapped[str] = mapped_column(Text, primary_key=True)
    created_at: Mapped[str] = mapped_column(Text)


class ArxivCategory(Base):
    __tablename__ = "arxiv_categories"
    code: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    group_name: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text)
    listed: Mapped[int] = mapped_column(Integer, server_default="1")
    updated_at: Mapped[str] = mapped_column(Text)


class ProfileTopic(Base):
    __tablename__ = "profile_topics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[str] = mapped_column(Text)


class ProfileMethodCategory(Base):
    __tablename__ = "profile_method_categories"
    category: Mapped[str] = mapped_column(Text, primary_key=True)
    created_at: Mapped[str] = mapped_column(Text)


class Claim(Base):
    __tablename__ = "claims"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text)
    source_ref: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[str] = mapped_column(Text)
    deleted_at: Mapped[str | None] = mapped_column(Text)


class Announcement(Base):
    __tablename__ = "announcements"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    announce_date: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text, default="rss")
    status: Mapped[str] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer)
    last_error: Mapped[str | None] = mapped_column(Text)
    published_at: Mapped[str | None] = mapped_column(Text)
    ready_at: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class Paper(Base):
    __tablename__ = "papers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    arxiv_id: Mapped[str] = mapped_column(Text)
    latest_version: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(Text)
    abstract: Mapped[str] = mapped_column(Text)
    authors: Mapped[str] = mapped_column(Text)
    categories: Mapped[str] = mapped_column(Text)
    submitted_at: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[str] = mapped_column(Text)


class PaperVersion(Base):
    __tablename__ = "paper_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id"))
    version: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[str] = mapped_column(Text)


class PaperText(Base):
    __tablename__ = "paper_texts"
    paper_version_id: Mapped[int] = mapped_column(ForeignKey("paper_versions.id"), primary_key=True)
    source: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[str] = mapped_column(Text)


class AnnouncementPaper(Base):
    __tablename__ = "announcement_papers"
    announcement_id: Mapped[int] = mapped_column(ForeignKey("announcements.id"), primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id"), primary_key=True)
    kind: Mapped[str] = mapped_column(Text)


class Search(Base):
    __tablename__ = "searches"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    period_start: Mapped[str] = mapped_column(Text)
    period_end: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    finished_at: Mapped[str | None] = mapped_column(Text)


class Review(Base):
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    period_start: Mapped[str] = mapped_column(Text)
    period_end: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    estimate_papers: Mapped[int | None] = mapped_column(Integer)
    estimate_low_micros: Mapped[int | None] = mapped_column(Integer)
    estimate_high_micros: Mapped[int | None] = mapped_column(Integer)
    limit_micros: Mapped[int | None] = mapped_column(Integer)
    profile_fingerprint: Mapped[str | None] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    error_detail: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    started_at: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[str | None] = mapped_column(Text)


class Screening(Base):
    __tablename__ = "screenings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id"))
    announcement_id: Mapped[int | None] = mapped_column(ForeignKey("announcements.id"))
    search_id: Mapped[int | None] = mapped_column(ForeignKey("searches.id"))
    review_id: Mapped[int | None] = mapped_column(ForeignKey("reviews.id"))
    paper_version: Mapped[int] = mapped_column(Integer)
    rank_similarity: Mapped[float] = mapped_column(Float)
    score: Mapped[int | None] = mapped_column(Integer)
    topic_score: Mapped[int | None] = mapped_column(Integer)
    method_score: Mapped[int | None] = mapped_column(Integer)
    relation: Mapped[str | None] = mapped_column(Text)
    grp: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    # Profile method the paper developed, recorded at screening; null on rows made before it was recorded.
    matched_method: Mapped[str | None] = mapped_column(Text)
    full_text_read: Mapped[int] = mapped_column(Integer, server_default="0")
    status: Mapped[str] = mapped_column(Text)
    # Category of the last analysis failure (reply_*, provider_unavailable, text_unavailable, other); set only with
    # status analysis_failed.
    failure_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[str] = mapped_column(Text)


class Judgement(Base):
    __tablename__ = "judgements"
    paper_version_id: Mapped[int] = mapped_column(ForeignKey("paper_versions.id"), primary_key=True)
    profile_fingerprint: Mapped[str] = mapped_column(Text, primary_key=True)
    topic_score: Mapped[int] = mapped_column(Integer)
    method_score: Mapped[int] = mapped_column(Integer)
    relation: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    matched_method: Mapped[str | None] = mapped_column(Text)
    full_text_read: Mapped[int] = mapped_column(Integer)
    model: Mapped[str | None] = mapped_column(Text)
    connection_id: Mapped[int | None] = mapped_column(ForeignKey("ai_connections.id"))
    connection_label: Mapped[str | None] = mapped_column(Text)
    action_id: Mapped[int | None] = mapped_column(ForeignKey("actions.id"))
    created_at: Mapped[str] = mapped_column(Text)


class Verdict(Base):
    __tablename__ = "verdicts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_version_id: Mapped[int] = mapped_column(ForeignKey("paper_versions.id"))
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"))
    verdict: Mapped[str] = mapped_column(Text)
    quote: Mapped[str | None] = mapped_column(Text)
    explanation: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    stale_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    screening_id: Mapped[int | None] = mapped_column(ForeignKey("screenings.id"))
    verdict_id: Mapped[int | None] = mapped_column(ForeignKey("verdicts.id"))
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id"))
    mark: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class MissedReport(Base):
    __tablename__ = "missed_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    arxiv_id: Mapped[str] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class Import(Base):
    __tablename__ = "imports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class ImportItem(Base):
    __tablename__ = "import_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    import_id: Mapped[int] = mapped_column(ForeignKey("imports.id"))
    arxiv_id: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)


class Draft(Base):
    __tablename__ = "drafts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(Text)
    stored_path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(Integer)
    consent_at: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class DraftConsent(Base):
    __tablename__ = "draft_consents"
    draft_id: Mapped[int] = mapped_column(ForeignKey("drafts.id"), primary_key=True)
    connection_id: Mapped[int] = mapped_column(ForeignKey("ai_connections.id"), primary_key=True)
    consented_at: Mapped[str] = mapped_column(Text)


class Proposal(Base):
    __tablename__ = "proposals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    import_id: Mapped[int | None] = mapped_column(ForeignKey("imports.id"))
    draft_id: Mapped[int | None] = mapped_column(ForeignKey("drafts.id"))
    arxiv_id: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    type: Mapped[str] = mapped_column(Text)
    payload: Mapped[str] = mapped_column(Text)
    idempotency_key: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer)
    max_attempts: Mapped[int] = mapped_column(Integer)
    next_run_at: Mapped[str] = mapped_column(Text)
    locked_at: Mapped[str | None] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    paused_reason: Mapped[str | None] = mapped_column(Text)
    scheduled_for: Mapped[str | None] = mapped_column(Text)
    action_id: Mapped[int | None] = mapped_column(ForeignKey("actions.id"))
    created_at: Mapped[str] = mapped_column(Text)
    finished_at: Mapped[str | None] = mapped_column(Text)


class SpendEntry(Base):
    __tablename__ = "spend_entries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    day: Mapped[str] = mapped_column(Text)
    stage: Mapped[str] = mapped_column(Text)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id"))
    review_id: Mapped[int | None] = mapped_column(ForeignKey("reviews.id"))
    connection_id: Mapped[int | None] = mapped_column(ForeignKey("ai_connections.id"))
    action_id: Mapped[int | None] = mapped_column(ForeignKey("actions.id"))
    attempt_kind: Mapped[str | None] = mapped_column(Text)
    provider_url: Mapped[str | None] = mapped_column(Text)
    connection_label: Mapped[str | None] = mapped_column(Text)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    outcome: Mapped[str | None] = mapped_column(Text)
    provider_status: Mapped[int | None] = mapped_column(Integer)
    composition: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    cost_class: Mapped[str] = mapped_column(Text, server_default="priced")
    cost_source: Mapped[str | None] = mapped_column(Text)
    reserved_micros: Mapped[int] = mapped_column(Integer)
    actual_micros: Mapped[int | None] = mapped_column(Integer)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
    settled_at: Mapped[str | None] = mapped_column(Text)


class Action(Base):
    __tablename__ = "actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(Text)
    trigger: Mapped[str] = mapped_column(Text)
    object_kind: Mapped[str | None] = mapped_column(Text)
    object_id: Mapped[int | None] = mapped_column(Integer)
    started_at: Mapped[str] = mapped_column(Text)
    finished_at: Mapped[str | None] = mapped_column(Text)
    outcome: Mapped[str | None] = mapped_column(Text)
    reason_key: Mapped[str | None] = mapped_column(Text)
    next_step_key: Mapped[str | None] = mapped_column(Text)
    unit_count: Mapped[int | None] = mapped_column(Integer)


class JobEvent(Base):
    __tablename__ = "job_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    action_id: Mapped[int] = mapped_column(ForeignKey("actions.id"))
    job_id: Mapped[int | None] = mapped_column(Integer)
    job_type: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    reason_key: Mapped[str | None] = mapped_column(Text)
    attempt: Mapped[int | None] = mapped_column(Integer)
    at: Mapped[str] = mapped_column(Text)


class CallPaper(Base):
    __tablename__ = "call_papers"
    spend_entry_id: Mapped[int] = mapped_column(ForeignKey("spend_entries.id"), primary_key=True)
    paper_version_id: Mapped[int] = mapped_column(ForeignKey("paper_versions.id"), primary_key=True)


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_version_id: Mapped[int] = mapped_column(ForeignKey("paper_versions.id"))
    action_id: Mapped[int | None] = mapped_column(ForeignKey("actions.id"))
    model: Mapped[str] = mapped_column(Text)
    connection_id: Mapped[int | None] = mapped_column(ForeignKey("ai_connections.id"))
    connection_label: Mapped[str | None] = mapped_column(Text)
    text_source: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text)
