"""Add methods and method categories to the interest profile."""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table(
        "profile_topics",
        recreate="always",
        table_args=(
            sa.CheckConstraint("kind IN ('topic', 'keyword', 'method')", name="ck_profile_topics_kind"),
            sa.CheckConstraint("length(text) BETWEEN 1 AND 500", name="ck_profile_topics_text_length"),
        ),
    ):
        pass
    op.create_table(
        "profile_method_categories",
        sa.Column("category", sa.Text(), primary_key=True),
        sa.Column("created_at", sa.Text(), nullable=False),
    )
    with op.batch_alter_table(
        "proposals",
        recreate="always",
        table_args=(
            sa.CheckConstraint("kind IN ('topic', 'claim', 'method')", name="ck_proposals_kind"),
            sa.CheckConstraint("status IN ('proposed', 'confirmed', 'rejected')", name="ck_proposals_status"),
            sa.CheckConstraint("(import_id IS NULL) <> (draft_id IS NULL)", name="ck_proposals_source"),
        ),
    ):
        pass
    op.add_column("researchers", sa.Column("methods_disclosure_ack_at", sa.Text(), nullable=True))


def downgrade() -> None:
    op.execute("DELETE FROM profile_topics WHERE kind = 'method'")
    with op.batch_alter_table(
        "profile_topics",
        recreate="always",
        table_args=(
            sa.CheckConstraint("kind IN ('topic', 'keyword')", name="ck_profile_topics_kind"),
            sa.CheckConstraint("length(text) BETWEEN 1 AND 500", name="ck_profile_topics_text_length"),
        ),
    ):
        pass
    op.drop_table("profile_method_categories")
    op.execute("DELETE FROM proposals WHERE kind = 'method'")
    with op.batch_alter_table(
        "proposals",
        recreate="always",
        table_args=(
            sa.CheckConstraint("kind IN ('topic', 'claim')", name="ck_proposals_kind"),
            sa.CheckConstraint("status IN ('proposed', 'confirmed', 'rejected')", name="ck_proposals_status"),
            sa.CheckConstraint("(import_id IS NULL) <> (draft_id IS NULL)", name="ck_proposals_source"),
        ),
    ):
        pass
    with op.batch_alter_table(
        "researchers",
        recreate="always",
        table_args=(sa.CheckConstraint("id = 1", name="ck_researchers_id"),),
    ) as batch_op:
        batch_op.drop_column("methods_disclosure_ack_at")
