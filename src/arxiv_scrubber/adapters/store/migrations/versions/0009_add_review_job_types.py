"""Allow the review estimate and run job types."""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

_JOB_TYPES = (
    "'poll_announcements', 'ingest_announcement', 'embed_profile', 'screen', 'analyse_paper', "
    "'extract_draft', 'import_papers', 'search', 'housekeeping'"
)
_REVIEW_JOB_TYPES = "'review_estimate', 'review_run'"  # keep in step with downgrade()


def upgrade() -> None:
    _rebuild_jobs(f"{_JOB_TYPES}, {_REVIEW_JOB_TYPES}")


def downgrade() -> None:
    op.execute("DELETE FROM jobs WHERE type IN ('review_estimate', 'review_run')")
    _rebuild_jobs(_JOB_TYPES)


def _rebuild_jobs(types: str) -> None:
    with op.batch_alter_table(
        "jobs",
        recreate="always",
        table_args=(
            sa.CheckConstraint(f"type IN ({types})", name="ck_jobs_type"),
            sa.CheckConstraint("json_valid(payload)", name="ck_jobs_payload"),
            sa.CheckConstraint("status IN ('queued', 'running', 'done', 'failed')", name="ck_jobs_status"),
        ),
    ):
        pass
    op.execute("CREATE INDEX IF NOT EXISTS ix_jobs_status_next_run ON jobs (status, next_run_at)")
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_jobs_idempotency_open ON jobs (idempotency_key) "
        "WHERE idempotency_key IS NOT NULL AND status IN ('queued', 'running')"
    )
