"""Add the answering role, the answer ledger stage and the question limit setting."""

import sqlalchemy as sa
from alembic import op

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None

_ROLES_BEFORE = "'reading', 'judging', 'judging_analysis'"
_ROLES_AFTER = f"{_ROLES_BEFORE}, 'answering'"
_STAGES_BEFORE = "'screen', 'analyse', 'extract', 'search', 'eval', 'judge'"
_STAGES_AFTER = f"{_STAGES_BEFORE}, 'answer'"
_DEFAULT_QUESTION_LIMIT_MICROS = "200000"
_ANSWER_ROWS = (
    ("role_bindings", "SELECT COUNT(*) FROM role_bindings WHERE role = 'answering'"),
    ("role_backups", "SELECT COUNT(*) FROM role_backups WHERE role = 'answering'"),
    ("spend_entries", "SELECT COUNT(*) FROM spend_entries WHERE stage = 'answer'"),
)
_SETTINGS_CONSTRAINTS = (
    sa.CheckConstraint("id = 1", name="ck_settings_id"),
    sa.CheckConstraint("daily_budget_micros >= 0", name="ck_settings_daily_budget_micros"),
    sa.CheckConstraint("top_n BETWEEN 0 AND 500", name="ck_settings_top_n"),
    sa.CheckConstraint("analysis_threshold BETWEEN 0 AND 100", name="ck_settings_analysis_threshold"),
)


def _widen_checks(roles: str, stages: str) -> None:
    for table, name in (("role_bindings", "ck_role_bindings_role"), ("role_backups", "ck_role_backups_role")):
        with op.batch_alter_table(table, recreate="always") as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"role IN ({roles})")
    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        batch.drop_constraint("ck_spend_entries_stage", type_="check")
        batch.create_check_constraint("ck_spend_entries_stage", f"stage IN ({stages})")


def upgrade() -> None:
    _widen_checks(_ROLES_AFTER, _STAGES_AFTER)
    op.add_column(
        "settings",
        sa.Column(
            "question_limit_micros",
            sa.Integer(),
            nullable=False,
            server_default=_DEFAULT_QUESTION_LIMIT_MICROS,
        ),
    )
    op.execute(
        sa.text("UPDATE settings SET question_limit_micros = MIN(:default, daily_budget_micros)").bindparams(
            default=int(_DEFAULT_QUESTION_LIMIT_MICROS)
        )
    )


def downgrade() -> None:
    """Refuse to downgrade while answering bindings, backups or answer ledger rows exist.

    Deleting them would silently drop the researcher's role binding or spend history, so the
    operator removes them deliberately first.
    """
    bind = op.get_bind()
    for table, query in _ANSWER_ROWS:
        count = bind.execute(sa.text(query)).scalar()
        if count:
            raise RuntimeError(f"Cannot downgrade 0021: {table} has {count} row(s) using the answering role or stage")
    with op.batch_alter_table("settings", recreate="always", table_args=_SETTINGS_CONSTRAINTS) as batch:
        batch.drop_column("question_limit_micros")
    _widen_checks(_ROLES_BEFORE, _STAGES_BEFORE)
