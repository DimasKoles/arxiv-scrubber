"""Add AI connections, role bindings, and cost-aware spend ledger entries."""

from urllib.parse import urlparse

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ai_connections",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("preset", sa.Text(), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("base_url", sa.Text(), nullable=True),
        sa.Column("api_key", sa.Text(), nullable=True),
        sa.Column("cost_class", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("tested_at", sa.Text(), nullable=True),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.CheckConstraint("kind IN ('api', 'cli')", name="ck_ai_connections_kind"),
        sa.CheckConstraint("length(label) BETWEEN 1 AND 80", name="ck_ai_connections_label"),
        sa.CheckConstraint("cost_class IN ('priced', 'free', 'subscription')", name="ck_ai_connections_cost_class"),
        sa.CheckConstraint(
            "status IN ('untested', 'working', 'failing', 'signed_out')", name="ck_ai_connections_status"
        ),
    )
    op.create_index(
        "ux_ai_connections_cli_preset", "ai_connections", ["preset"], unique=True, sqlite_where=sa.text("kind = 'cli'")
    )
    op.create_table(
        "role_bindings",
        sa.Column("role", sa.Text(), primary_key=True),
        sa.Column(
            "connection_id", sa.Integer(), sa.ForeignKey("ai_connections.id", ondelete="RESTRICT"), nullable=False
        ),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("evaluated", sa.Integer(), nullable=False, server_default="0"),
        sa.CheckConstraint("role IN ('reading', 'judging', 'judging_analysis')", name="ck_role_bindings_role"),
    )
    _rebuild_spend_entries(with_connection=True)
    op.create_index("ix_spend_entries_day_cost_class", "spend_entries", ["day", "cost_class"])
    _migrate_settings()


def downgrade() -> None:
    _restore_settings()
    op.drop_index("ix_spend_entries_day_cost_class", table_name="spend_entries")
    _rebuild_spend_entries(with_connection=False)
    op.drop_table("role_bindings")
    op.drop_index("ux_ai_connections_cli_preset", table_name="ai_connections")
    op.drop_table("ai_connections")


def _rebuild_spend_entries(*, with_connection: bool) -> None:
    with op.batch_alter_table("spend_entries", recreate="always") as batch:
        if with_connection:
            batch.add_column(
                sa.Column(
                    "connection_id",
                    sa.Integer(),
                    sa.ForeignKey(
                        "ai_connections.id", name="fk_spend_entries_connection_id_ai_connections", ondelete="SET NULL"
                    ),
                    nullable=True,
                )
            )
            batch.add_column(sa.Column("cost_class", sa.Text(), nullable=False, server_default="priced"))
            batch.add_column(sa.Column("input_tokens", sa.Integer(), nullable=True))
            batch.add_column(sa.Column("output_tokens", sa.Integer(), nullable=True))
            batch.create_check_constraint(
                "ck_spend_entries_cost_class", "cost_class IN ('priced', 'free', 'subscription')"
            )
        else:
            batch.drop_constraint("ck_spend_entries_cost_class", type_="check")
            batch.drop_column("output_tokens")
            batch.drop_column("input_tokens")
            batch.drop_column("cost_class")
            batch.drop_column("connection_id")


def _migrate_settings() -> None:
    connection = op.get_bind()
    row = (
        connection.execute(
            sa.text(
                "SELECT id, provider_base_url, provider_api_key, model_screen, model_analyse, "
                "model_extract, updated_at "
                "FROM settings WHERE provider_base_url IS NOT NULL OR provider_api_key IS NOT NULL"
            )
        )
        .mappings()
        .first()
    )
    if row is None:
        return
    base_url = row["provider_base_url"]
    host = urlparse(base_url or "").hostname or ""
    is_openrouter = host == "openrouter.ai" or host.endswith(".openrouter.ai")
    preset = "openrouter" if is_openrouter else "compatible"
    cost_class = "free" if _is_local(host) else "priced"
    result = connection.execute(
        sa.text(
            "INSERT INTO ai_connections "
            "(kind, preset, label, base_url, api_key, cost_class, status, created_at) "
            "VALUES ('api', :preset, :label, :base_url, :api_key, :cost_class, 'working', :created_at)"
        ),
        {
            "preset": preset,
            "label": "OpenRouter" if is_openrouter else "Compatible endpoint",
            "base_url": None if is_openrouter else base_url,
            "api_key": row["provider_api_key"],
            "cost_class": cost_class,
            "created_at": row["updated_at"],
        },
    )
    connection.execute(sa.text("UPDATE settings SET provider_api_key = NULL WHERE id = :id"), {"id": row["id"]})
    connection_id = result.lastrowid
    bindings = (("reading", row["model_extract"]), ("judging", row["model_screen"]))
    for role, model in bindings:
        if model is not None:
            connection.execute(
                sa.text(
                    "INSERT INTO role_bindings (role, connection_id, model, evaluated) "
                    "VALUES (:role, :connection_id, :model, 0)"
                ),
                {"role": role, "connection_id": connection_id, "model": model},
            )
    if row["model_analyse"] is not None and row["model_analyse"] != row["model_screen"]:
        connection.execute(
            sa.text(
                "INSERT INTO role_bindings (role, connection_id, model, evaluated) "
                "VALUES ('judging_analysis', :connection_id, :model, 0)"
            ),
            {"connection_id": connection_id, "model": row["model_analyse"]},
        )


def _restore_settings() -> None:
    connection = op.get_bind()
    row = (
        connection.execute(
            sa.text(
                "SELECT id, preset, base_url, api_key FROM ai_connections "
                "WHERE kind = 'api' AND status = 'working' ORDER BY id LIMIT 1"
            )
        )
        .mappings()
        .first()
    )
    if row is None:
        return
    bindings: dict[str, str] = dict(
        connection.execute(
            sa.text("SELECT role, model FROM role_bindings WHERE connection_id = :connection_id"),
            {"connection_id": row["id"]},
        ).all()
    )
    connection.execute(
        sa.text(
            "UPDATE settings SET provider_base_url = :base_url, provider_api_key = :api_key, "
            "model_screen = :model_screen, model_analyse = :model_analyse, model_extract = :model_extract"
        ),
        {
            "base_url": "https://openrouter.ai/api/v1" if row["preset"] == "openrouter" else row["base_url"],
            "api_key": row["api_key"],
            "model_screen": bindings.get("judging"),
            "model_analyse": bindings.get("judging_analysis", bindings.get("judging")),
            "model_extract": bindings.get("reading"),
        },
    )


def _is_local(host: str) -> bool:
    return host in {"localhost", "127.0.0.1", "::1"} or (bool(host) and "." not in host)
