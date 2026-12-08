"""Rebind Gemini judging models that cannot be used through the preset."""

from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        UPDATE role_bindings
        SET model = 'gemini-2.5-flash'
        WHERE role IN ('judging', 'judging_analysis')
          AND model = 'gemini-2.5-pro'
          AND connection_id IN (
              SELECT id FROM ai_connections WHERE preset = 'gemini'
          )
        """
    )


def downgrade() -> None:
    # The old model cannot be inferred from a later user-selected Flash binding.
    pass
