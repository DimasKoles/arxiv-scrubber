"""Create profile and claim tables."""

from arxiv_scrubber.adapters.store.migrations.sql import execute_staged

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    execute_staged(2, "up")


def downgrade() -> None:
    execute_staged(2, "down")
