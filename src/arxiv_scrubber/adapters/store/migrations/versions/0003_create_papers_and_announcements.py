"""Create paper and announcement tables."""

from arxiv_scrubber.adapters.store.migrations.sql import execute_staged

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    execute_staged(3, "up")


def downgrade() -> None:
    execute_staged(3, "down")
