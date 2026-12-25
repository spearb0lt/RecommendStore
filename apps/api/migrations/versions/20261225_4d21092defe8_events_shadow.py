"""events shadow

The table a shadow challenger's slates are logged to (configs/rollout.yaml, mode: shadow).

Revision ID: 4d21092defe8
Revises: db1cbe91f0be
Create Date: 2026-12-25 18:32:59.324980
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "4d21092defe8"
down_revision: str | None = "db1cbe91f0be"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    json = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
    op.create_table(
        "events_shadow",
        sa.Column(
            "id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), autoincrement=True, nullable=False
        ),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("live_request_id", sa.String(length=32), nullable=False),
        sa.Column("surface", sa.String(length=40), nullable=False),
        sa.Column("champion_policy", sa.String(length=64), nullable=False),
        sa.Column("challenger_policy", sa.String(length=64), nullable=False),
        sa.Column("served_by", sa.String(length=64), nullable=False),
        sa.Column("slate", json, nullable=False),
        sa.Column("exploration", json, nullable=False),
        sa.Column("rng_seed", sa.BigInteger(), nullable=False),
        sa.Column("k", sa.Integer(), nullable=False),
        sa.Column("overlap_at_k", sa.Float(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("fallback_used", sa.Boolean(), nullable=False),
        sa.Column("error", sa.String(length=80), nullable=True),
        sa.Column("is_simulated", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_shadow_live_request", "events_shadow", ["live_request_id"], unique=False)
    op.create_index("ix_shadow_surface_ts", "events_shadow", ["surface", "ts"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_shadow_surface_ts", table_name="events_shadow")
    op.drop_index("ix_shadow_live_request", table_name="events_shadow")
    op.drop_table("events_shadow")
