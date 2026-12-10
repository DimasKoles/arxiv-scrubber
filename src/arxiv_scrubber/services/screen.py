"""Screen an announcement: embed, rank every paper for free, score the top candidates within budget."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.embed import Embedder
from arxiv_scrubber.adapters.llm.client import ChatModel, LimitReached, PriceUnknown, ProviderUnavailable, SignInExpired
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Claim,
    Feedback,
    Paper,
    PaperVersion,
    ProfileMethodCategory,
    ProfileTopic,
    Screening,
    Search,
    Setting,
)
from arxiv_scrubber.adapters.store.vectors import all_vectors, get_vectors, upsert_vector
from arxiv_scrubber.domain.relevance import Group, Relation, needs_analysis, order_key, place
from arxiv_scrubber.services.judge import FullTextFetcher, JudgeResult, judge, stored_judgement
from arxiv_scrubber.services.ranking import FEEDBACK_WINDOW_DAYS, max_cosine, rank_similarity

_LOG = logging.getLogger("arxiv_scrubber")
_FINISHED = {"scored", "analysis_queued", "analysed", "analysis_failed"}
JUDGE_CAP = 150
METHOD_PREFILTER = 300
METHOD_SIMILARITY_MIN = 0.35


class ScreenVerdict(BaseModel):
    """The fixed schema of the one-score screening reply, kept for the evaluation runner."""

    score: int = Field(ge=0, le=100)
    reason: str = Field(max_length=300)


def embed_profile(session: Session, embedder: Embedder) -> None:
    """Replace the stored vectors of every topic, keyword and non-deleted claim."""
    topics = list(session.scalars(select(ProfileTopic).order_by(ProfileTopic.id)))
    claims = list(session.scalars(select(Claim).where(Claim.deleted_at.is_(None)).order_by(Claim.id)))
    keys = [f"topic:{topic.id}" for topic in topics] + [f"claim:{claim.id}" for claim in claims]
    texts = [topic.text for topic in topics] + [claim.text for claim in claims]
    vectors = embedder.embed(texts) if texts else []
    session.connection().exec_driver_sql("DELETE FROM vec_profile_items")
    for key, vector in zip(keys, vectors, strict=True):
        upsert_vector(session, "vec_profile_items", key, vector)


def rank_announcement(session: Session, announcement_id: int, *, embedder: Embedder, now: datetime) -> None:
    """Embed and rank every paper of an announcement for free; no model call, nothing is judged or marked ready."""
    announcement = session.get(Announcement, announcement_id)
    if announcement is None:
        raise ValueError("announcement not found")
    _rank_announcement(session, announcement, embedder, now)


def _rank_announcement(
    session: Session, announcement: Announcement, embedder: Embedder, now: datetime
) -> tuple[list[Paper], dict[int, list[float]], list[Screening]]:
    rows = [
        (paper, kind)
        for paper, kind in session.execute(
            select(Paper, AnnouncementPaper.kind)
            .join(AnnouncementPaper, AnnouncementPaper.paper_id == Paper.id)
            .where(AnnouncementPaper.announcement_id == announcement.id)
            .order_by(Paper.id)
        )
    ]
    papers = [paper for paper, _ in rows]
    vectors = _paper_vectors(session, embedder, rows)
    profile = list(all_vectors(session, "vec_profile_items").values())
    relevant, not_relevant = _feedback_vectors(session, now)
    screenings = _rank(
        session,
        papers,
        vectors,
        profile,
        relevant,
        not_relevant,
        _iso(now),
        announcement_id=announcement.id,
    )
    return papers, vectors, screenings


def screen_announcement(
    session: Session,
    announcement_id: int,
    *,
    embedder: Embedder,
    llm: ChatModel | None,
    now: datetime,
    full_text: FullTextFetcher,
    job_id: int | None = None,
    judge_cap: int = JUDGE_CAP,
    model: str | None = None,
    connection_id: int | None = None,
    cost_class: str = "priced",
) -> None:
    """Rank every paper of an announcement, judge the candidates, queue analysis, and mark it ready.

    A subscribed category's papers are all judged up to ``judge_cap``; the rest keep their free ranking. A method
    category's papers are judged only after a free similarity pre-filter, and only a paper that studies a method is
    placed in a group.
    """
    announcement = session.get(Announcement, announcement_id)
    if announcement is None:
        raise ValueError("announcement not found")
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    timestamp = _iso(now)
    papers, vectors, screenings = _rank_announcement(session, announcement, embedder, now)

    method_category = session.get(ProfileMethodCategory, announcement.category) is not None
    if method_category:
        candidates = _method_candidates(session, screenings, vectors, judge_cap)
    else:
        candidates = _top_candidates(screenings, judge_cap)
    _judge(
        session,
        candidates,
        {p.id: p for p in papers},
        llm=llm,
        model=model or settings.model_screen,
        connection_id=connection_id,
        cost_class=cost_class,
        full_text=full_text,
        job_id=job_id,
        now=now,
        method_category=method_category,
    )

    _queue_analysis(session, screenings, settings, timestamp)
    announcement.status = "ready"
    announcement.last_error = None
    announcement.ready_at = timestamp
    _LOG.info(
        "announcement screened",
        extra={"announcement": announcement.id, "paper_count": len(papers), "candidate_count": len(candidates)},
    )


def screen_search(
    session: Session,
    search_id: int,
    paper_ids: list[int],
    *,
    embedder: Embedder,
    llm: ChatModel | None,
    now: datetime,
    full_text: FullTextFetcher,
    job_id: int | None = None,
    judge_cap: int = JUDGE_CAP,
    model: str | None = None,
    connection_id: int | None = None,
    cost_class: str = "priced",
) -> None:
    """Rank and judge one historical search without starting deep analysis."""
    search = session.get(Search, search_id)
    if search is None:
        raise ValueError("search not found")
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    timestamp = _iso(now)
    papers = list(session.scalars(select(Paper).where(Paper.id.in_(paper_ids)).order_by(Paper.id))) if paper_ids else []
    vectors = _paper_vectors(session, embedder, [(paper, "new") for paper in papers])
    profile = list(all_vectors(session, "vec_profile_items").values())
    relevant, not_relevant = _feedback_vectors(session, now)
    screenings = _rank(
        session,
        papers,
        vectors,
        profile,
        relevant,
        not_relevant,
        timestamp,
        search_id=search.id,
    )
    _judge(
        session,
        _top_candidates(screenings, judge_cap),
        {paper.id: paper for paper in papers},
        llm=llm,
        model=model or settings.model_screen,
        connection_id=connection_id,
        cost_class=cost_class,
        full_text=full_text,
        job_id=job_id,
        now=now,
        method_category=False,
    )
    if search.status != "failed":
        search.status = "ready"
        search.finished_at = timestamp


def screen_search_limit(session: Session, search_id: int, now: datetime) -> None:
    """Finish a one-off search after a provider limit, leaving unjudged papers explicit and rerunnable."""
    search = session.get(Search, search_id)
    if search is None:
        raise ValueError("search not found")
    timestamp = _iso(now)
    for screening in session.scalars(
        select(Screening).where(Screening.search_id == search_id, Screening.status == "ranked")
    ):
        version_id = session.scalar(
            select(PaperVersion.id).where(
                PaperVersion.paper_id == screening.paper_id, PaperVersion.version == screening.paper_version
            )
        )
        stored = stored_judgement(session, version_id) if version_id is not None else None
        if stored is not None and stored.relation is not None:
            _store_judgement(screening, stored, stored.relation, False)  # judged before the limit, only not yet placed
        else:
            screening.status = "not_judged_limit"
        screening.updated_at = timestamp
    search.status, search.last_error, search.finished_at = "ready", "The model limit was reached.", timestamp


def _paper_vectors(session: Session, embedder: Embedder, rows: list[tuple[Paper, str]]) -> dict[int, list[float]]:
    stored = get_vectors(session, "vec_papers", [paper.id for paper, _ in rows])
    stale = [paper for paper, kind in rows if paper.id not in stored or kind == "replaced"]
    if stale:
        for paper, vector in zip(stale, embedder.embed([f"{p.title}\n{p.abstract}" for p in stale]), strict=True):
            upsert_vector(session, "vec_papers", paper.id, vector)
            stored[paper.id] = vector
    return {int(key): vector for key, vector in stored.items()}


def _feedback_vectors(session: Session, now: datetime) -> tuple[list[list[float]], list[list[float]]]:
    cutoff = _iso(now - timedelta(days=FEEDBACK_WINDOW_DAYS))
    marks = session.execute(
        select(Feedback.paper_id, Feedback.mark).where(
            Feedback.mark.in_(("relevant", "not_relevant")), Feedback.created_at >= cutoff
        )
    ).all()
    vectors = get_vectors(session, "vec_papers", sorted({paper_id for paper_id, _ in marks}))
    relevant = [vectors[paper_id] for paper_id, mark in marks if mark == "relevant" and paper_id in vectors]
    not_relevant = [vectors[paper_id] for paper_id, mark in marks if mark == "not_relevant" and paper_id in vectors]
    return relevant, not_relevant


def _rank(
    session: Session,
    papers: list[Paper],
    vectors: dict[int, list[float]],
    profile: list[list[float]],
    relevant: list[list[float]],
    not_relevant: list[list[float]],
    timestamp: str,
    *,
    announcement_id: int | None = None,
    search_id: int | None = None,
) -> list[Screening]:
    if (announcement_id is None) == (search_id is None):
        raise ValueError("screening needs exactly one owner")
    if announcement_id is not None:
        owner_filter = Screening.announcement_id == announcement_id
    else:
        owner_filter = Screening.search_id == search_id
    existing = {screening.paper_id: screening for screening in session.scalars(select(Screening).where(owner_filter))}
    screenings: list[Screening] = []
    for paper in papers:
        similarity = rank_similarity(vectors[paper.id], profile, relevant, not_relevant)
        screening = existing.get(paper.id)
        if screening is None:
            screening = Screening(
                paper_id=paper.id,
                announcement_id=announcement_id,
                search_id=search_id,
                paper_version=paper.latest_version,
                rank_similarity=similarity,
                score=None,
                reason=None,
                status="ranked",
                created_at=timestamp,
                updated_at=timestamp,
            )
            session.add(screening)
        elif screening.paper_version != paper.latest_version or screening.status not in _FINISHED:
            screening.paper_version = paper.latest_version
            screening.rank_similarity = similarity
            screening.score = None
            screening.topic_score = None
            screening.method_score = None
            screening.relation = None
            screening.matched_method = None
            screening.grp = None
            screening.reason = None
            screening.full_text_read = 0
            screening.status = "ranked"
            screening.updated_at = timestamp
        screenings.append(screening)
    session.flush()
    return screenings


def _top_candidates(screenings: list[Screening], cap: int) -> list[Screening]:
    return sorted(screenings, key=lambda s: (-s.rank_similarity, s.paper_id))[: max(cap, 0)]


def _method_candidates(
    session: Session, screenings: list[Screening], vectors: dict[int, list[float]], cap: int
) -> list[Screening]:
    """Pre-filter a method category for free: the top papers by similarity to the methods, or any above the floor."""
    method_ids = set(session.scalars(select(ProfileTopic.id).where(ProfileTopic.kind == "method")))
    methods = [v for key, v in all_vectors(session, "vec_profile_items").items() if _is_method(str(key), method_ids)]
    if not methods:
        return []  # without methods a method category contributes nothing (AC-03)
    similar = sorted(
        ((max_cosine(vectors[s.paper_id], methods), s) for s in screenings),
        key=lambda pair: (-pair[0], pair[1].paper_id),
    )
    kept = [
        s
        for index, (similarity, s) in enumerate(similar)
        if index < METHOD_PREFILTER or similarity >= METHOD_SIMILARITY_MIN
    ]
    return kept[: max(cap, 0)]


def _is_method(key: str, method_ids: set[int]) -> bool:
    kind, _, identifier = key.partition(":")
    return kind == "topic" and identifier.isdigit() and int(identifier) in method_ids


def _judge(
    session: Session,
    candidates: list[Screening],
    papers: dict[int, Paper],
    *,
    llm: ChatModel | None,
    model: str | None,
    full_text: FullTextFetcher,
    job_id: int | None,
    now: datetime,
    method_category: bool,
    connection_id: int | None = None,
    cost_class: str = "priced",
) -> None:
    """Store the two-axis judgement and group of each candidate that is not finished yet."""
    pending = [s for s in candidates if s.status not in _FINISHED]
    if not pending or llm is None or not model:
        return
    timestamp = _iso(now)
    try:
        results = judge(
            session,
            llm,
            [papers[s.paper_id] for s in pending],
            model=model,
            job_id=job_id,
            now=now,
            full_text=full_text,
            connection_id=connection_id,
            cost_class=cost_class,
        )
    except (LimitReached, SignInExpired):
        raise
    except (PriceUnknown, ProviderUnavailable):
        _LOG.warning("judging provider unavailable")
        return
    failures = 0
    for screening, result in zip(pending, results, strict=True):
        if result.status == "not_judged_limit":
            screening.status = "ranked_only_budget"
        elif result.relation is None:
            failures += 1
            continue
        else:
            _store_judgement(screening, result, result.relation, method_category)
        screening.updated_at = timestamp
    if failures:
        _LOG.warning("judgement failed for some papers", extra={"failure_count": failures})
    session.flush()


def _store_judgement(screening: Screening, result: JudgeResult, relation: Relation, method_category: bool) -> None:
    group = place(relation, result.topic_score, result.method_score)
    if method_category and relation is not Relation.STUDIES_METHOD:
        group = Group.NONE
    screening.score = max(result.topic_score, result.method_score)
    screening.topic_score = result.topic_score
    screening.method_score = result.method_score
    screening.relation = relation.value
    screening.grp = group.value
    screening.reason = result.reason
    screening.matched_method = result.matched_method
    screening.full_text_read = int(result.full_text_read)
    screening.status = "scored"


def _queue_analysis(session: Session, screenings: list[Screening], settings: Setting, timestamp: str) -> None:
    due = sorted(
        (
            s
            for s in screenings
            if s.status in {"scored", "analysis_queued"} and s.grp is not None and needs_analysis(Group(s.grp))
        ),
        key=lambda s: (order_key(s.topic_score or 0, s.method_score or 0), s.id),
    )
    for screening in due:
        version_id = session.scalar(
            select(PaperVersion.id).where(
                PaperVersion.paper_id == screening.paper_id, PaperVersion.version == screening.paper_version
            )
        )
        if version_id is None:
            raise ValueError("paper version not found")
        screening.status = "analysis_queued"
        screening.updated_at = timestamp
        enqueue(
            session,
            "analyse_paper",
            {"paper_version_id": version_id, "screening_id": screening.id},
            idempotency_key=f"analyse:{version_id}:{settings.profile_revision}",
        )
    session.flush()


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
