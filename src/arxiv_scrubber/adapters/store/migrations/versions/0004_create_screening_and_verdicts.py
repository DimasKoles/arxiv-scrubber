"""Create screening and verdict tables."""

from arxiv_scrubber.adapters.store.migrations.sql import execute_staged

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    execute_staged(4, "up")


def downgrade() -> None:
    execute_staged(4, "down")
