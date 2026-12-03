"""Add run scheduling fields and connection-specific draft consent."""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("settings") as batch:
        batch.add_column(sa.Column("run_times", sa.Text(), nullable=False, server_default='["05:30"]'))
        batch.add_column(sa.Column("time_zone", sa.Text(), nullable=False, server_default="UTC"))
    _rebuild_jobs(with_schedule=True)
    op.create_table(
        "draft_consents",
        sa.Column("draft_id", sa.Integer(), sa.ForeignKey("drafts.id", ondelete="CASCADE"), primary_key=True),
        sa.Column(
            "connection_id", sa.Integer(), sa.ForeignKey("ai_connections.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("consented_at", sa.Text(), nullable=False),
    )
    connection = op.get_bind()
    connection.execute(
        sa.text(
            "INSERT INTO draft_consents (draft_id, connection_id, consented_at) "
            "SELECT drafts.id, ai_connections.id, drafts.consent_at FROM drafts "
            "CROSS JOIN ai_connections WHERE drafts.consent_at IS NOT NULL "
            "AND ai_connections.kind = 'api' AND ai_connections.status = 'working'"
        )
    )


def downgrade() -> None:
    op.drop_table("draft_consents")
    _rebuild_jobs(with_schedule=False)
    with op.batch_alter_table("settings", recreate="always", copy_from=_settings_table()) as batch:
        batch.drop_column("time_zone")
        batch.drop_column("run_times")


def _rebuild_jobs(*, with_schedule: bool) -> None:
    with op.batch_alter_table("jobs", recreate="always") as batch:
        if with_schedule:
            batch.add_column(sa.Column("paused_reason", sa.Text(), nullable=True))
            batch.add_column(sa.Column("scheduled_for", sa.Text(), nullable=True))
            batch.create_check_constraint("ck_jobs_paused_reason", "paused_reason IN ('limit_reached', 'signed_out')")
        else:
            batch.drop_constraint("ck_jobs_paused_reason", type_="check")
            batch.drop_column("scheduled_for")
            batch.drop_column("paused_reason")
    op.execute("CREATE INDEX IF NOT EXISTS ix_jobs_status_next_run ON jobs (status, next_run_at)")
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_jobs_idempotency_open ON jobs (idempotency_key) "
        "WHERE idempotency_key IS NOT NULL AND status IN ('queued', 'running')"
    )


def _settings_table() -> sa.Table:
    metadata = sa.MetaData()
    return sa.Table(
        "settings",
        metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("daily_budget_micros", sa.Integer(), nullable=False, server_default="2000000"),
        sa.Column("provider_base_url", sa.Text(), nullable=True),
        sa.Column("provider_api_key", sa.Text(), nullable=True),
        sa.Column("model_screen", sa.Text(), nullable=True),
        sa.Column("model_analyse", sa.Text(), nullable=True),
        sa.Column("model_extract", sa.Text(), nullable=True),
        sa.Column("top_n", sa.Integer(), nullable=False, server_default="40"),
        sa.Column("analysis_threshold", sa.Integer(), nullable=False, server_default="70"),
        sa.Column("embedding_model", sa.Text(), nullable=False, server_default="'BAAI/bge-small-en-v1.5'"),
        sa.Column("profile_revision", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("run_times", sa.Text(), nullable=False, server_default='["05:30"]'),
        sa.Column("time_zone", sa.Text(), nullable=False, server_default="UTC"),
        sa.Column("updated_at", sa.Text(), nullable=False),
        sa.CheckConstraint("id = 1"),
        sa.CheckConstraint("daily_budget_micros >= 0"),
        sa.CheckConstraint("top_n BETWEEN 0 AND 500"),
        sa.CheckConstraint("analysis_threshold BETWEEN 0 AND 100"),
    )
