"""Record the matched profile method on judgements and screenings; index the overview and analytics reads."""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None

# The staged schema already indexes verdicts by claim (ix_verdicts_claim), feedback by verdict (ux_feedback_verdict) and
# announcement papers by paper (ix_announcement_papers_paper); only screenings by paper and group is new.
INDEXES = (("ix_screenings_paper_grp", "screenings", ["paper_id", "grp"]),)


def upgrade() -> None:
    with op.batch_alter_table("judgements") as batch:
        batch.add_column(sa.Column("matched_method", sa.Text(), nullable=True))
    with op.batch_alter_table("screenings") as batch:
        batch.add_column(sa.Column("matched_method", sa.Text(), nullable=True))
    for name, table, columns in INDEXES:
        op.create_index(name, table, columns)


def downgrade() -> None:
    for name, table, _ in INDEXES:
        op.drop_index(name, table_name=table)
    with op.batch_alter_table("screenings") as batch:
        batch.drop_column("matched_method")
    with op.batch_alter_table("judgements") as batch:
        batch.drop_column("matched_method")
