"""Add the arXiv category catalogue, seeded from the bundled taxonomy snapshot, and the last sync time."""

import json
from datetime import UTC, datetime
from importlib.resources import files

import sqlalchemy as sa
from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    table = op.create_table(
        "arxiv_categories",
        sa.Column("code", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("group_name", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("listed", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("updated_at", sa.Text(), nullable=False),
        sa.CheckConstraint("source IN ('bundled', 'synced', 'custom')", name="ck_arxiv_categories_source"),
    )
    with op.batch_alter_table("settings") as batch:
        batch.add_column(sa.Column("categories_synced_at", sa.Text(), nullable=True))
    snapshot = json.loads(files("arxiv_scrubber").joinpath("data", "arxiv_taxonomy.json").read_text("utf-8"))
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    op.bulk_insert(
        table,
        [
            {
                "code": entry["code"],
                "name": entry["name"],
                "group_name": entry["group"],
                "source": "bundled",
                "listed": 1,
                "updated_at": now,
            }
            for entry in snapshot
        ],
    )


def downgrade() -> None:
    with op.batch_alter_table("settings") as batch:
        batch.drop_column("categories_synced_at")
    op.drop_table("arxiv_categories")
