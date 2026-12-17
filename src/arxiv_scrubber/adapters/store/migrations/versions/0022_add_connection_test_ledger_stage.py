"""Add a distinct spend-ledger stage for connection probes."""

import sqlalchemy as sa
from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None

_BEFORE = "'screen', 'analyse', 'extract', 'search', 'eval', 'judge', 'answer'"
_AFTER = f"{_BEFORE}, 'connection_test'"


def _set_stages(stages: str) -> None:
    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        batch.drop_constraint("ck_spend_entries_stage", type_="check")
        batch.create_check_constraint("ck_spend_entries_stage", f"stage IN ({stages})")


def upgrade() -> None:
    _set_stages(_AFTER)
    op.add_column("ai_connections", sa.Column("test_model", sa.Text(), nullable=True))


def downgrade() -> None:
    # The probes were ledgered as reading-sized calls before this revision; keep their cost in the day's total.
    op.execute("UPDATE spend_entries SET stage = 'extract' WHERE stage = 'connection_test'")
    op.drop_column("ai_connections", "test_model")
    _set_stages(_BEFORE)
