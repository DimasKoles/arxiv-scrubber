"""Store provider price lists for cross-process estimates."""

import sqlalchemy as sa
from alembic import op

revision = "0026"
down_revision = "0025"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "provider_prices",
        sa.Column("base_url", sa.Text(), primary_key=True),
        sa.Column("prices", sa.Text(), nullable=False),
        sa.Column("fetched_at", sa.Text(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("provider_prices")
