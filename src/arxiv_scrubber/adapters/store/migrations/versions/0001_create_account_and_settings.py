"""Create the account and settings tables."""

from arxiv_scrubber.adapters.store.migrations.sql import execute_staged

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    execute_staged(1, "up")


def downgrade() -> None:
    execute_staged(1, "down")
