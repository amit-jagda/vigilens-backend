"""add_audio_schedule_times

Revision ID: 0031
Revises: 0030
Create Date: 2026-12-11 12:15:00.000000
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '0031'
down_revision = '0030'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        'audio_summary_settings',
        sa.Column('transcribe_time', sa.String(length=5), server_default='22:00', nullable=False),
    )
    op.add_column(
        'audio_summary_settings',
        sa.Column('summary_time', sa.String(length=5), server_default='23:00', nullable=False),
    )


def downgrade() -> None:
    op.drop_column('audio_summary_settings', 'summary_time')
    op.drop_column('audio_summary_settings', 'transcribe_time')
