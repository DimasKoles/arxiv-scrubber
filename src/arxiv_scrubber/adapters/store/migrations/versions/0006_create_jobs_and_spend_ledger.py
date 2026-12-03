"""Create the durable jobs and spend-ledger tables."""

from arxiv_scrubber.adapters.store.migrations.sql import execute_staged

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    execute_staged(6, "up")


def downgrade() -> None:
    execute_staged(6, "down")
