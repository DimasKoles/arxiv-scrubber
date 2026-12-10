"""Generator of a one-year dataset for the overview and analytics timing test."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta

from sqlalchemy import insert
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    Claim,
    Feedback,
    Paper,
    PaperVersion,
    ProfileCategory,
    Screening,
    Verdict,
)

STAMP = "2026-01-01T00:00:00Z"
CATEGORIES = ("astro-ph.CO", "astro-ph.GA", "hep-th")
ANNOUNCE_DAYS = 250
PAPERS_PER_DAY = 400
CLAIMS = 6
METHODS = ("Bayesian inference", "N-body simulation", "Weak lensing", "Neural emulators")
VERDICTS = ("supports", "contradicts", "extends", "unclear", "unrelated")
CHUNK = 10_000


@dataclass(frozen=True)
class Dataset:
    """What the generator wrote and the filters that exercise it."""

    first_day: date
    last_day: date
    papers: int
    screenings: int
    claim_ids: tuple[int, ...]


def _announce_days(today: date) -> list[date]:
    days: list[date] = []
    day = today
    while len(days) < ANNOUNCE_DAYS:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return days[::-1]


def _bulk(session: Session, model: type, rows: list[dict[str, object]]) -> None:
    for start in range(0, len(rows), CHUNK):
        session.execute(insert(model), rows[start : start + CHUNK])


def generate(session: Session, today: date, *, seed: int = 7) -> Dataset:
    """Write about 250 announce days of screened papers, claims and verdicts into an initialised database."""
    rng = random.Random(seed)  # noqa: S311
    days = _announce_days(today)
    for category in CATEGORIES:
        if session.get(ProfileCategory, category) is None:
            session.add(ProfileCategory(category=category, created_at=STAMP))
    claims = [
        Claim(text=f"Research claim {number}", source="manual", created_at=STAMP, updated_at=STAMP)
        for number in range(CLAIMS)
    ]
    session.add_all(claims)
    session.flush()

    announcement_ids: dict[tuple[date, str], int] = {}
    for day in days:
        for category in CATEGORIES:
            row = Announcement(
                announce_date=day.isoformat(), category=category, status="ready", attempts=0, created_at=STAMP
            )
            session.add(row)
            session.flush()
            announcement_ids[(day, category)] = row.id

    papers: list[dict[str, object]] = []
    paper_days: list[tuple[date, str]] = []
    for day in days:
        for _ in range(PAPERS_PER_DAY):
            primary = rng.choice(CATEGORIES)
            listed = [primary] + ([rng.choice(CATEGORIES)] if rng.random() < 0.1 else [])
            arxiv_id = f"{day:%y%m}.{len(papers):06d}"
            papers.append(
                {
                    "arxiv_id": arxiv_id,
                    "latest_version": 1,
                    "title": f"Title {arxiv_id}",
                    "abstract": "abstract",
                    "authors": "[]",
                    "categories": json.dumps(sorted(set(listed))),
                    "submitted_at": f"{day.isoformat()}T00:00:00Z",
                    "created_at": STAMP,
                    "updated_at": STAMP,
                }
            )
            paper_days.append((day, primary))
    _bulk(session, Paper, papers)
    session.flush()
    paper_ids = list(range(1, len(papers) + 1))
    _bulk(session, PaperVersion, [{"paper_id": pid, "version": 1, "created_at": STAMP} for pid in paper_ids])

    screenings: list[dict[str, object]] = []
    analysed: list[int] = []
    for pid, (day, primary) in zip(paper_ids, paper_days, strict=True):
        draw = rng.random()
        group = "direct" if draw < 0.04 else "other" if draw < 0.09 else "none"
        deep = group == "direct" and rng.random() < 0.5
        if deep:
            analysed.append(pid)
        screenings.append(
            {
                "paper_id": pid,
                "announcement_id": announcement_ids[(day, primary)],
                "paper_version": 1,
                "rank_similarity": rng.random(),
                "score": rng.randint(0, 100),
                "topic_score": rng.randint(0, 100),
                "method_score": rng.randint(0, 100),
                "grp": group,
                "matched_method": rng.choice(METHODS) if group == "other" and rng.random() < 0.8 else None,
                "reason": "reason" if group != "none" else None,
                "status": "analysed" if deep else "scored",
                "created_at": STAMP,
                "updated_at": STAMP,
            }
        )
    _bulk(session, Screening, screenings)

    verdicts: list[dict[str, object]] = []
    for pid in analysed:
        for claim in claims:
            verdicts.append(
                {
                    "paper_version_id": pid,
                    "claim_id": claim.id,
                    "verdict": rng.choice(VERDICTS),
                    "quote": "a quoted passage",
                    "model": "m",
                    "created_at": STAMP,
                }
            )
    _bulk(session, Verdict, verdicts)
    session.flush()
    disputed = [
        {
            "verdict_id": number,
            "paper_id": verdicts[number - 1]["paper_version_id"],
            "mark": "disagree",
            "created_at": STAMP,
        }
        for number in range(1, len(verdicts) + 1)
        if rng.random() < 0.02
    ]
    _bulk(session, Feedback, disputed)
    session.commit()
    return Dataset(days[0], days[-1], len(papers), len(screenings), tuple(claim.id for claim in claims))
