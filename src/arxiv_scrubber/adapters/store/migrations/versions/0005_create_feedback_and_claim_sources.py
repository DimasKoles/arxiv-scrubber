"""Create feedback and claim-source tables."""

from arxiv_scrubber.adapters.store.migrations.sql import execute_staged

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    execute_staged(5, "up")


def downgrade() -> None:
    execute_staged(5, "down")
