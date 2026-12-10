"""Add ordered role backups and persisted connection-switch history."""

import sqlalchemy as sa
from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("ai_connections") as batch:
        batch.add_column(sa.Column("unavailable_until", sa.Text(), nullable=True))
    op.create_table(
        "role_backups",
        sa.Column("role", sa.Text(), primary_key=True),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column(
            "connection_id", sa.Integer(), sa.ForeignKey("ai_connections.id", ondelete="RESTRICT"), nullable=False
        ),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("allow_paid", sa.Integer(), nullable=False, server_default="0"),
        sa.CheckConstraint("role IN ('reading', 'judging', 'judging_analysis')", name="ck_role_backups_role"),
    )
    op.create_table(
        "role_switches",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column(
            "from_connection_id", sa.Integer(), sa.ForeignKey("ai_connections.id", ondelete="RESTRICT"), nullable=False
        ),
        sa.Column(
            "to_connection_id", sa.Integer(), sa.ForeignKey("ai_connections.id", ondelete="SET NULL"), nullable=True
        ),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("at", sa.Text(), nullable=False),
    )
    op.create_index("ix_role_switches_at", "role_switches", ["at"])


def downgrade() -> None:
    op.drop_index("ix_role_switches_at", table_name="role_switches")
    op.drop_table("role_switches")
    op.drop_table("role_backups")
    with op.batch_alter_table("ai_connections") as batch:
        batch.drop_column("unavailable_until")
