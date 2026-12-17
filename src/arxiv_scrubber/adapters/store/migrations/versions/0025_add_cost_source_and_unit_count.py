"""Add cost provenance and action unit counts."""

import sqlalchemy as sa
from alembic import op

revision = "0025"
down_revision = "0024"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        batch.add_column(sa.Column("cost_source", sa.Text(), nullable=True))
        batch.create_check_constraint("ck_spend_entries_cost_source", "cost_source IN ('reported', 'estimate')")

    with op.batch_alter_table("actions", recreate="always") as batch:
        batch.add_column(sa.Column("unit_count", sa.Integer(), nullable=True))
        batch.create_check_constraint("ck_actions_unit_count", "unit_count IS NULL OR unit_count >= 0")


def downgrade() -> None:
    with op.batch_alter_table("actions", recreate="always") as batch:
        batch.drop_constraint("ck_actions_unit_count", type_="check")
        batch.drop_column("unit_count")

    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        batch.drop_constraint("ck_spend_entries_cost_source", type_="check")
        batch.drop_column("cost_source")
