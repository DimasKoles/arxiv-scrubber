"""Add action, journal, and provenance storage for run transparency."""

import sqlalchemy as sa
from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "actions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("trigger", sa.Text(), nullable=False),
        sa.Column("object_kind", sa.Text(), nullable=True),
        sa.Column("object_id", sa.Integer(), nullable=True),
        sa.Column("started_at", sa.Text(), nullable=False),
        sa.Column("finished_at", sa.Text(), nullable=True),
        sa.Column("outcome", sa.Text(), nullable=True),
        sa.Column("reason_key", sa.Text(), nullable=True),
        sa.Column("next_step_key", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "kind IN ('analyse_now', 'import', 'draft_extraction', 'run_now', 'initial_review', "
            "'paper_question', 'period_search', 'connection_test', 'digest_run', 'evaluation')",
            name="ck_actions_kind",
        ),
        sa.CheckConstraint("trigger IN ('button', 'schedule', 'tool')", name="ck_actions_trigger"),
        sa.CheckConstraint(
            "object_kind IN ('paper', 'question', 'draft', 'review', 'connection', 'announcement', 'search', 'import')",
            name="ck_actions_object_kind",
        ),
        sa.CheckConstraint("outcome IN ('finished', 'stopped', 'failed', 'interrupted')", name="ck_actions_outcome"),
    )
    op.create_index("ix_actions_started_at", "actions", ["started_at"])
    op.create_index("ix_actions_kind_finished", "actions", ["kind", "finished_at"])

    with op.batch_alter_table("jobs", recreate="always") as batch:
        batch.add_column(
            sa.Column(
                "action_id",
                sa.Integer(),
                sa.ForeignKey("actions.id", name="fk_jobs_action", ondelete="SET NULL"),
                nullable=True,
            )
        )
    op.create_index("ix_jobs_action", "jobs", ["action_id"])

    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        batch.add_column(
            sa.Column(
                "action_id",
                sa.Integer(),
                sa.ForeignKey("actions.id", name="fk_spend_entries_action", ondelete="SET NULL"),
                nullable=True,
            )
        )
        batch.add_column(sa.Column("attempt_kind", sa.Text(), nullable=True))
        batch.add_column(sa.Column("provider_url", sa.Text(), nullable=True))
        batch.add_column(sa.Column("connection_label", sa.Text(), nullable=True))
        batch.add_column(sa.Column("duration_ms", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("outcome", sa.Text(), nullable=True))
        batch.add_column(sa.Column("provider_status", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("composition", sa.Text(), nullable=True))
        batch.create_check_constraint(
            "ck_spend_entries_attempt_kind", "attempt_kind IN ('first', 'retry', 'repair', 'switch')"
        )
        batch.create_check_constraint(
            "ck_spend_entries_outcome",
            "outcome IN ('ok', 'invalid_reply', 'provider_error', 'refused', 'interrupted')",
        )
    op.create_index("ix_spend_entries_created", "spend_entries", ["created_at", "id"])
    op.create_index("ix_spend_entries_action", "spend_entries", ["action_id"])

    op.create_table(
        "job_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("action_id", sa.Integer(), sa.ForeignKey("actions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=True),
        sa.Column("job_type", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("reason_key", sa.Text(), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=True),
        sa.Column("at", sa.Text(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('started', 'finished', 'failed', 'retried', 'paused', 'resumed', 'interrupted')",
            name="ck_job_events_kind",
        ),
    )
    op.create_index("ix_job_events_at", "job_events", ["at"])
    op.create_index("ix_job_events_action", "job_events", ["action_id"])

    op.create_table(
        "call_papers",
        sa.Column(
            "spend_entry_id", sa.Integer(), sa.ForeignKey("spend_entries.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column(
            "paper_version_id", sa.Integer(), sa.ForeignKey("paper_versions.id", ondelete="CASCADE"), primary_key=True
        ),
    )
    op.create_index("ix_call_papers_paper_version", "call_papers", ["paper_version_id"])

    with op.batch_alter_table("judgements", recreate="always") as batch:
        batch.add_column(sa.Column("model", sa.Text(), nullable=True))
        batch.add_column(
            sa.Column(
                "connection_id",
                sa.Integer(),
                sa.ForeignKey("ai_connections.id", name="fk_judgements_connection", ondelete="SET NULL"),
                nullable=True,
            )
        )
        batch.add_column(sa.Column("connection_label", sa.Text(), nullable=True))
        batch.add_column(
            sa.Column(
                "action_id",
                sa.Integer(),
                sa.ForeignKey("actions.id", name="fk_judgements_action", ondelete="SET NULL"),
                nullable=True,
            )
        )
    op.create_index("ix_judgements_connection", "judgements", ["connection_id"])
    op.create_index("ix_judgements_action", "judgements", ["action_id"])

    op.create_table(
        "analysis_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "paper_version_id", sa.Integer(), sa.ForeignKey("paper_versions.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("action_id", sa.Integer(), sa.ForeignKey("actions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column(
            "connection_id", sa.Integer(), sa.ForeignKey("ai_connections.id", ondelete="SET NULL"), nullable=True
        ),
        sa.Column("connection_label", sa.Text(), nullable=True),
        sa.Column("text_source", sa.Text(), nullable=True),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.CheckConstraint("text_source IN ('abstract', 'html', 'pdf')", name="ck_analysis_runs_text_source"),
    )
    op.create_index("ix_analysis_runs_paper_version", "analysis_runs", ["paper_version_id", "created_at"])
    op.create_index("ix_analysis_runs_action", "analysis_runs", ["action_id"])
    op.create_index("ix_analysis_runs_connection", "analysis_runs", ["connection_id"])

    op.add_column("settings", sa.Column("confirm_threshold_micros", sa.Integer(), nullable=True))
    with op.batch_alter_table("settings", recreate="always") as batch:
        batch.create_check_constraint("ck_settings_confirm_threshold_micros", "confirm_threshold_micros >= 0")


def downgrade() -> None:
    with op.batch_alter_table("settings", recreate="always") as batch:
        batch.drop_constraint("ck_settings_confirm_threshold_micros", type_="check")
        batch.drop_column("confirm_threshold_micros")

    op.drop_index("ix_analysis_runs_connection", table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_action", table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_paper_version", table_name="analysis_runs")
    op.drop_table("analysis_runs")

    op.drop_index("ix_judgements_action", table_name="judgements")
    op.drop_index("ix_judgements_connection", table_name="judgements")
    with op.batch_alter_table("judgements", recreate="always") as batch:
        batch.drop_constraint("fk_judgements_action", type_="foreignkey")
        batch.drop_constraint("fk_judgements_connection", type_="foreignkey")
        batch.drop_column("action_id")
        batch.drop_column("connection_label")
        batch.drop_column("connection_id")
        batch.drop_column("model")

    op.drop_index("ix_call_papers_paper_version", table_name="call_papers")
    op.drop_table("call_papers")
    op.drop_index("ix_job_events_action", table_name="job_events")
    op.drop_index("ix_job_events_at", table_name="job_events")
    op.drop_table("job_events")

    op.drop_index("ix_spend_entries_action", table_name="spend_entries")
    op.drop_index("ix_spend_entries_created", table_name="spend_entries")
    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        batch.drop_constraint("ck_spend_entries_outcome", type_="check")
        batch.drop_constraint("ck_spend_entries_attempt_kind", type_="check")
        batch.drop_constraint("fk_spend_entries_action", type_="foreignkey")
        batch.drop_column("composition")
        batch.drop_column("provider_status")
        batch.drop_column("outcome")
        batch.drop_column("duration_ms")
        batch.drop_column("connection_label")
        batch.drop_column("provider_url")
        batch.drop_column("attempt_kind")
        batch.drop_column("action_id")

    op.drop_index("ix_jobs_action", table_name="jobs")
    with op.batch_alter_table("jobs", recreate="always") as batch:
        batch.drop_constraint("fk_jobs_action", type_="foreignkey")
        batch.drop_column("action_id")

    op.drop_index("ix_actions_kind_finished", table_name="actions")
    op.drop_index("ix_actions_started_at", table_name="actions")
    op.drop_table("actions")
