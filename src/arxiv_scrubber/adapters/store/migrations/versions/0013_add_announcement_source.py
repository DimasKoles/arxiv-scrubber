"""Record whether an announcement came from RSS or a backfill query."""

import sqlalchemy as sa
from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("announcements") as batch:
        batch.add_column(sa.Column("source", sa.Text(), nullable=False, server_default="rss"))


def downgrade() -> None:
    with op.batch_alter_table("announcements") as batch:
        batch.drop_column("source")
