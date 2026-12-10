"""Index the overview's latest-screened-version window."""

from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None

_INDEX = "ix_screenings_paper_version_id"


def upgrade() -> None:
    op.create_index(_INDEX, "screenings", ["paper_id", "paper_version", "id"])


def downgrade() -> None:
    op.drop_index(_INDEX, table_name="screenings")
