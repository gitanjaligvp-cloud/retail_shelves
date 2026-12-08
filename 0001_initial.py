"""initial

Revision ID: 0001
Revises:
Create Date: 2025-01-01
"""
from alembic import op
import sqlalchemy as sa

revision = '0001'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'scans',
        sa.Column('id',             sa.Integer(),  primary_key=True, index=True),
        sa.Column('timestamp',      sa.DateTime(), nullable=False),
        sa.Column('ts_source',      sa.String(10), nullable=False, server_default='auto'),
        sa.Column('source',         sa.String(20), nullable=False, server_default='upload'),
        sa.Column('count',          sa.Integer(),  nullable=False),
        sa.Column('status',         sa.String(20), nullable=False),
        sa.Column('fill_pct',       sa.Float(),    nullable=True),
        sa.Column('inference_ms',   sa.Float(),    nullable=True),
        sa.Column('conf_threshold', sa.Float(),    nullable=True),
        sa.Column('iou_threshold',  sa.Float(),    nullable=True),
        sa.Column('created_at',     sa.DateTime(), nullable=False, server_default=sa.func.now()),
    )


def downgrade():
    op.drop_table('scans')
