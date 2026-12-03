"""Add initial reviews, cached judgements, and review-scoped ledger entries."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.sql.schema import SchemaItem

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "reviews",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("period_start", sa.Text(), nullable=False),
        sa.Column("period_end", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("estimate_papers", sa.Integer(), nullable=True),
        sa.Column("estimate_low_micros", sa.Integer(), nullable=True),
        sa.Column("estimate_high_micros", sa.Integer(), nullable=True),
        sa.Column("limit_micros", sa.Integer(), nullable=True),
        sa.Column("profile_fingerprint", sa.Text(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.Column("started_at", sa.Text(), nullable=True),
        sa.Column("finished_at", sa.Text(), nullable=True),
        sa.CheckConstraint("period_end >= period_start", name="ck_reviews_period"),
        sa.CheckConstraint(
            "status IN ('estimating', 'awaiting_confirmation', 'running', 'done', 'limit_reached', 'failed')",
            name="ck_reviews_status",
        ),
        sa.CheckConstraint("limit_micros > 0", name="ck_reviews_limit_micros"),
    )
    _rebuild_screenings(include_review_columns=True)
    op.create_table(
        "judgements",
        sa.Column(
            "paper_version_id",
            sa.Integer(),
            sa.ForeignKey("paper_versions.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("profile_fingerprint", sa.Text(), primary_key=True),
        sa.Column("topic_score", sa.Integer(), nullable=False),
        sa.Column("method_score", sa.Integer(), nullable=False),
        sa.Column("relation", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("full_text_read", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.CheckConstraint("topic_score BETWEEN 0 AND 100", name="ck_judgements_topic_score"),
        sa.CheckConstraint("method_score BETWEEN 0 AND 100", name="ck_judgements_method_score"),
        sa.CheckConstraint(
            "relation IN ('same_problem', 'studies_method', 'applies_method_elsewhere', "
            "'neighbouring_topic', 'unrelated')",
            name="ck_judgements_relation",
        ),
        sa.CheckConstraint("length(reason) <= 300", name="ck_judgements_reason_length"),
    )
    _rebuild_spend_entries(include_review_column=True)


def downgrade() -> None:
    op.execute("DELETE FROM spend_entries WHERE review_id IS NOT NULL OR stage = 'judge'")
    _rebuild_spend_entries(include_review_column=False)
    op.execute("DELETE FROM screenings WHERE review_id IS NOT NULL")
    _rebuild_screenings(include_review_columns=False)
    op.drop_table("judgements")
    op.drop_table("reviews")


def _rebuild_screenings(*, include_review_columns: bool) -> None:
    table_args: tuple[sa.CheckConstraint, ...]
    status_values = (
        "'ranked', 'scored', 'ranked_only_budget', 'screened_only_budget', "
        "'analysis_queued', 'analysed', 'analysis_failed'"
    )
    if include_review_columns:
        status_values += ", 'not_judged_limit', 'not_analysed_limit', 'judge_failed'"
        table_args = (
            sa.CheckConstraint("score BETWEEN 0 AND 100", name="ck_screenings_score"),
            sa.CheckConstraint("topic_score BETWEEN 0 AND 100", name="ck_screenings_topic_score"),
            sa.CheckConstraint("method_score BETWEEN 0 AND 100", name="ck_screenings_method_score"),
            sa.CheckConstraint(
                "relation IN ('same_problem', 'studies_method', 'applies_method_elsewhere', "
                "'neighbouring_topic', 'unrelated')",
                name="ck_screenings_relation",
            ),
            sa.CheckConstraint("grp IN ('direct', 'other', 'none')", name="ck_screenings_group"),
            sa.CheckConstraint(f"status IN ({status_values})", name="ck_screenings_status"),
            sa.CheckConstraint(
                "(announcement_id IS NOT NULL) + (search_id IS NOT NULL) + (review_id IS NOT NULL) = 1",
                name="ck_screenings_owner",
            ),
        )
    else:
        table_args = (
            sa.CheckConstraint("score BETWEEN 0 AND 100", name="ck_screenings_score"),
            sa.CheckConstraint(f"status IN ({status_values})", name="ck_screenings_status"),
            sa.CheckConstraint("(announcement_id IS NULL) <> (search_id IS NULL)", name="ck_screenings_owner"),
        )
    with op.batch_alter_table(
        "screenings",
        recreate="always",
        copy_from=_screenings_table(has_review_columns=not include_review_columns),
        table_args=table_args,
    ) as batch_op:
        if include_review_columns:
            batch_op.add_column(
                sa.Column(
                    "review_id",
                    sa.Integer(),
                    sa.ForeignKey("reviews.id", name="fk_screenings_review_id_reviews", ondelete="CASCADE"),
                    nullable=True,
                )
            )
            batch_op.add_column(sa.Column("topic_score", sa.Integer(), nullable=True))
            batch_op.add_column(sa.Column("method_score", sa.Integer(), nullable=True))
            batch_op.add_column(sa.Column("relation", sa.Text(), nullable=True))
            batch_op.add_column(sa.Column("grp", sa.Text(), nullable=True))
            batch_op.add_column(sa.Column("full_text_read", sa.Integer(), nullable=False, server_default="0"))
            batch_op.create_index("ux_screenings_review_paper", ["review_id", "paper_id"], unique=True)
        else:
            batch_op.drop_index("ux_screenings_review_paper")
            batch_op.drop_column("full_text_read")
            batch_op.drop_column("grp")
            batch_op.drop_column("relation")
            batch_op.drop_column("method_score")
            batch_op.drop_column("topic_score")
            batch_op.drop_column("review_id")


def _rebuild_spend_entries(*, include_review_column: bool) -> None:
    stages = "'screen', 'analyse', 'extract', 'search', 'eval'"
    if include_review_column:
        stages += ", 'judge'"
    table_args = (
        sa.CheckConstraint(f"stage IN ({stages})", name="ck_spend_entries_stage"),
        sa.CheckConstraint("reserved_micros >= 0", name="ck_spend_entries_reserved_micros"),
        sa.CheckConstraint("actual_micros >= 0", name="ck_spend_entries_actual_micros"),
        sa.CheckConstraint("status IN ('reserved', 'settled', 'released')", name="ck_spend_entries_status"),
    )
    with op.batch_alter_table(
        "spend_entries",
        recreate="always",
        copy_from=_spend_entries_table(has_review_column=not include_review_column),
        table_args=table_args,
    ) as batch_op:
        if include_review_column:
            batch_op.add_column(
                sa.Column(
                    "review_id",
                    sa.Integer(),
                    sa.ForeignKey("reviews.id", name="fk_spend_entries_review_id_reviews", ondelete="SET NULL"),
                    nullable=True,
                )
            )
        else:
            batch_op.drop_column("review_id")


def _screenings_table(*, has_review_columns: bool) -> sa.Table:
    metadata = sa.MetaData()
    columns: list[SchemaItem] = [
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id", ondelete="CASCADE"), nullable=False),
        sa.Column(
            "announcement_id",
            sa.Integer(),
            sa.ForeignKey("announcements.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("search_id", sa.Integer(), sa.ForeignKey("searches.id", ondelete="CASCADE"), nullable=True),
        sa.Column("paper_version", sa.Integer(), nullable=False),
        sa.Column("rank_similarity", sa.Float(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.Text(), nullable=False),
    ]
    if has_review_columns:
        columns[4:4] = [
            sa.Column(
                "review_id",
                sa.Integer(),
                sa.ForeignKey("reviews.id", name="fk_screenings_review_id_reviews", ondelete="CASCADE"),
                nullable=True,
            ),
        ]
        columns[8:8] = [
            sa.Column("topic_score", sa.Integer(), nullable=True),
            sa.Column("method_score", sa.Integer(), nullable=True),
            sa.Column("relation", sa.Text(), nullable=True),
            sa.Column("grp", sa.Text(), nullable=True),
        ]
        columns.insert(13, sa.Column("full_text_read", sa.Integer(), nullable=False, server_default="0"))
    table = sa.Table("screenings", metadata, *columns)
    sa.Index("ux_screenings_announcement_paper", table.c.announcement_id, table.c.paper_id, unique=True)
    sa.Index("ux_screenings_search_paper", table.c.search_id, table.c.paper_id, unique=True)
    sa.Index("ix_screenings_paper", table.c.paper_id)
    if has_review_columns:
        sa.Index("ux_screenings_review_paper", table.c.review_id, table.c.paper_id, unique=True)
    return table


def _spend_entries_table(*, has_review_column: bool) -> sa.Table:
    metadata = sa.MetaData()
    columns: list[SchemaItem] = [
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("day", sa.Text(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("reserved_micros", sa.Integer(), nullable=False),
        sa.Column("actual_micros", sa.Integer(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.Column("settled_at", sa.Text(), nullable=True),
    ]
    if has_review_column:
        columns.insert(
            4,
            sa.Column(
                "review_id",
                sa.Integer(),
                sa.ForeignKey("reviews.id", name="fk_spend_entries_review_id_reviews", ondelete="SET NULL"),
                nullable=True,
            ),
        )
    table = sa.Table("spend_entries", metadata, *columns)
    sa.Index("ix_spend_entries_day", table.c.day)
    sa.Index("ix_spend_entries_job", table.c.job_id)
    return table
