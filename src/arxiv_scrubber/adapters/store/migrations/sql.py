"""Execution support for the staged SQL files that define the schema."""

from __future__ import annotations

from pathlib import Path

from alembic import op


def execute_staged(number: int, direction: str) -> None:
    """Execute each statement from one immutable staged schema file."""
    names = {
        1: "create_account_and_settings",
        2: "create_profile_and_claims",
        3: "create_papers_and_announcements",
        4: "create_screening_and_verdicts",
        5: "create_feedback_and_claim_sources",
        6: "create_jobs_and_spend_ledger",
    }
    filename = f"{number:02d}_{names[number]}.{direction}.sql"
    path = Path(__file__).parents[5] / "docs" / "features" / "research-digest" / "migrations" / filename
    # The staged schema currently has no semicolons in literals or trigger bodies.
    statements = path.read_text(encoding="utf-8").split(";")
    for statement in statements:
        if statement.strip():
            op.get_bind().exec_driver_sql(statement)
