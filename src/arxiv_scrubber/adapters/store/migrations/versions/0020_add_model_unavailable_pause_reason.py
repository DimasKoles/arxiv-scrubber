"""Record missing model connections separately from subscription sign-outs."""

from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("jobs", recreate="always") as batch:
        batch.drop_constraint("ck_jobs_paused_reason", type_="check")
        batch.create_check_constraint(
            "ck_jobs_paused_reason", "paused_reason IN ('limit_reached', 'signed_out', 'model_unavailable')"
        )
    op.execute(
        "UPDATE jobs SET paused_reason = 'model_unavailable' "
        "WHERE paused_reason = 'signed_out' AND NOT EXISTS (SELECT 1 FROM ai_connections)"
    )


def downgrade() -> None:
    op.execute("UPDATE jobs SET paused_reason = 'signed_out' WHERE paused_reason = 'model_unavailable'")
    with op.batch_alter_table("jobs", recreate="always") as batch:
        batch.drop_constraint("ck_jobs_paused_reason", type_="check")
        batch.create_check_constraint("ck_jobs_paused_reason", "paused_reason IN ('limit_reached', 'signed_out')")
