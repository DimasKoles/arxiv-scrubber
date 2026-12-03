"""Add interface-language preferences."""

import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

_RESEARCHER_CONSTRAINTS = (sa.CheckConstraint("id = 1", name="ck_researchers_id"),)
_SETTINGS_CONSTRAINTS = (
    sa.CheckConstraint("id = 1", name="ck_settings_id"),
    sa.CheckConstraint("daily_budget_micros >= 0", name="ck_settings_daily_budget_micros"),
    sa.CheckConstraint("top_n BETWEEN 0 AND 500", name="ck_settings_top_n"),
    sa.CheckConstraint("analysis_threshold BETWEEN 0 AND 100", name="ck_settings_analysis_threshold"),
)


def upgrade() -> None:
    with op.batch_alter_table("researchers", recreate="always", table_args=_RESEARCHER_CONSTRAINTS) as batch:
        batch.add_column(sa.Column("ui_language", sa.Text(), nullable=True))
        batch.create_check_constraint("ck_researchers_ui_language", "ui_language IN ('en', 'uk', 'ru')")
    with op.batch_alter_table("settings", recreate="always", table_args=_SETTINGS_CONSTRAINTS) as batch:
        batch.add_column(sa.Column("explanations_follow_ui", sa.Integer(), nullable=False, server_default=sa.text("0")))


def downgrade() -> None:
    with op.batch_alter_table("settings", recreate="always", table_args=_SETTINGS_CONSTRAINTS) as batch:
        batch.drop_column("explanations_follow_ui")
    with op.batch_alter_table("researchers", recreate="always", table_args=_RESEARCHER_CONSTRAINTS) as batch:
        batch.drop_constraint("ck_researchers_ui_language", type_="check")
        batch.drop_column("ui_language")
